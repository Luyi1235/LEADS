"""Gradient-based optimization utilities for the sectioned RCAIDE VLM path.

The current optimizer is a one-dimensional proof of concept over the layout
morph fraction. It uses the pinned RCAIDE native VLM solver and JAX gradients;
it does not model viscous drag, trim, omitted aircraft components or Mission
performance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from ..adapters import sectioned_aircraft_to_vlm_distribution
from ..geometry.aircraft import (
    AircraftGeometry,
    morph_aircraft_points,
)
from ..geometry.continuity import c1_constrained_morph_points
from ..geometry.quality import PatchSeam


@dataclass(frozen=True)
class VLMFlightCondition:
    """Fixed subsonic operating condition for the current VLM objective."""

    angle_of_attack_deg: float = 3.0
    mach: float = 0.30
    speed_of_sound_m_s: float = 340.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.angle_of_attack_deg):
            raise ValueError("angle_of_attack_deg must be finite.")
        if not np.isfinite(self.mach) or not 0.0 < self.mach < 1.0:
            raise ValueError("mach must be finite and strictly between 0 and 1.")
        if (
            not np.isfinite(self.speed_of_sound_m_s)
            or self.speed_of_sound_m_s <= 0.0
        ):
            raise ValueError("speed_of_sound_m_s must be finite and positive.")


def _rcaide_context(flight_condition: VLMFlightCondition):
    try:
        from RCAIDE.Framework.Core import Data
        from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM import VLM
    except ImportError as error:
        raise ImportError(
            "The pinned RCAIDE submodule must be installed to evaluate native VLM."
        ) from error

    settings = Data()
    settings.leading_edge_suction_multiplier = 1.0
    settings.use_VORLAX_matrix_calculation = False
    settings.use_surrogate = False
    settings.horizontal_tail_dynamic_pressure_ratio = 1.0

    conditions = Data()
    conditions.aerodynamics = Data()
    conditions.aerodynamics.angles = Data()
    conditions.aerodynamics.angles.alpha = np.array(
        [[np.deg2rad(flight_condition.angle_of_attack_deg)]]
    )
    conditions.aerodynamics.angles.beta = np.zeros((1, 1))
    conditions.freestream = Data()
    conditions.freestream.mach_number = np.array(
        [[flight_condition.mach]], dtype=float
    )
    conditions.freestream.velocity = np.array(
        [[flight_condition.mach * flight_condition.speed_of_sound_m_s]],
        dtype=float,
    )
    conditions.static_stability = Data()
    conditions.static_stability.pitch_rate = np.zeros((1, 1))
    conditions.static_stability.roll_rate = np.zeros((1, 1))
    conditions.static_stability.yaw_rate = np.zeros((1, 1))
    return Data, VLM, settings, conditions


def _build_solver_geometry(
    Data: Any,
    aircraft: AircraftGeometry,
    point_arrays: Mapping[str, Any],
    cg: Any,
    xp: Any,
):
    vd = sectioned_aircraft_to_vlm_distribution(
        aircraft, point_arrays, n_cases=1, xp=xp
    )
    patch_areas = vd.wing_areas[0]
    reference_area = xp.sum(patch_areas)
    all_points = xp.concatenate(
        [xp.reshape(point_arrays[key], (-1, 3)) for key in aircraft.patch_ids],
        axis=0,
    )
    reference_span = xp.max(all_points[:, 1]) - xp.min(all_points[:, 1])
    reference_chord = reference_area / reference_span

    geometry = Data()
    geometry.reference_area = reference_area
    geometry.reference_span = reference_span
    geometry.reference_chord = reference_chord
    geometry.mass_properties = Data()
    geometry.mass_properties.center_of_gravity = cg[None, :]
    geometry.wings = Data()
    for index, patch_id in enumerate(aircraft.patch_ids):
        wing = Data()
        wing.tag = patch_id
        wing.xz_plane_symmetric = False
        wing.areas = Data()
        wing.areas.reference = patch_areas[index]
        geometry.wings[patch_id] = wing
    geometry.networks = []
    return geometry, vd


def evaluate_cross_layout_vlm(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    alpha: Any,
    *,
    cg_a: Any,
    cg_b: Any,
    flight_condition: VLMFlightCondition = VLMFlightCondition(),
    variant: str = "linear",
    seams: Mapping[str, PatchSeam] | None = None,
    xp: Any = np,
    rcaide_context: tuple[Any, Any, Any, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate native RCAIDE VLM coefficients for one layout morph fraction.

    alpha may be a JAX tracer. For C1-constrained geometry, provide a static
    seam map with calibrated transverse scales. The same seam map is used
    throughout a differentiable optimization call.
    """
    if variant == "linear":
        point_arrays = morph_aircraft_points(
            aircraft_a, aircraft_b, alpha, xp=xp
        )
    elif variant == "c1_constrained":
        if seams is None:
            raise ValueError("C1-constrained VLM evaluation requires seam metadata.")
        point_arrays = c1_constrained_morph_points(
            aircraft_a, aircraft_b, seams, alpha, xp=xp
        )
    else:
        raise ValueError("variant must be 'linear' or 'c1_constrained'.")

    if rcaide_context is None:
        Data, VLM, settings, conditions = _rcaide_context(flight_condition)
    else:
        Data, VLM, settings, conditions = rcaide_context

    cg = (
        (1.0 - alpha) * xp.asarray(cg_a)
        + alpha * xp.asarray(cg_b)
    )
    geometry, vd = _build_solver_geometry(
        Data, aircraft_a, point_arrays, cg, xp
    )
    results = VLM(conditions, settings, geometry, VD=vd)
    lift = results.CLift[0, 0]
    induced_drag = results.CDrag_induced[0, 0]
    moment = results.CM[0, 0]
    lift_to_induced_drag = lift / (induced_drag + 1.0e-12)
    return {
        "CLift": lift,
        "CDrag_induced": induced_drag,
        "CM": moment,
        "CL_over_CDi": lift_to_induced_drag,
        "reference_area": geometry.reference_area,
        "reference_span": geometry.reference_span,
        "reference_chord": geometry.reference_chord,
        "panel_count": vd.n_cp,
    }


def maximize_morph_lift_to_induced_drag(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    *,
    cg_a: Any,
    cg_b: Any,
    flight_condition: VLMFlightCondition = VLMFlightCondition(),
    variant: str = "c1_constrained",
    seams: Mapping[str, PatchSeam] | None = None,
    initial_alpha: float = 0.5,
    max_iterations: int = 50,
    gradient_tolerance: float = 1.0e-8,
) -> dict[str, Any]:
    """Maximize CL/CDi over alpha in [0, 1] using JAX + L-BFGS-B.

    This is an initial scalar optimizer demonstrating the full
    geometry -> C1 constraint -> native VLM -> gradient -> optimizer chain.
    It is not a complete aircraft design optimizer.
    """
    initial = float(initial_alpha)
    if not np.isfinite(initial) or not 0.0 <= initial <= 1.0:
        raise ValueError("initial_alpha must lie in [0, 1].")
    if (
        isinstance(max_iterations, bool)
        or int(max_iterations) != max_iterations
        or max_iterations < 1
    ):
        raise ValueError("max_iterations must be a positive integer.")
    if seams is None and variant == "c1_constrained":
        raise ValueError("C1-constrained optimization requires seam metadata.")

    try:
        import jax
        import jax.numpy as jnp
        from scipy.optimize import minimize
    except ImportError as error:
        raise ImportError(
            "Install the project JAX extra and SciPy to run morph optimization."
        ) from error

    jax.config.update("jax_enable_x64", True)
    context = _rcaide_context(flight_condition)

    def objective(alpha):
        coefficients = evaluate_cross_layout_vlm(
            aircraft_a,
            aircraft_b,
            alpha,
            cg_a=cg_a,
            cg_b=cg_b,
            flight_condition=flight_condition,
            variant=variant,
            seams=seams,
            xp=jnp,
            rcaide_context=context,
        )
        return -coefficients["CL_over_CDi"]

    value_and_gradient = jax.jit(jax.value_and_grad(objective))

    def scipy_objective(values):
        value, gradient = value_and_gradient(jnp.asarray(values[0]))
        return float(value), np.asarray([float(gradient)], dtype=float)

    result = minimize(
        scipy_objective,
        x0=np.asarray([initial], dtype=float),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, 1.0)],
        options={
            "maxiter": int(max_iterations),
            "gtol": float(gradient_tolerance),
        },
    )

    alpha_opt = float(result.x[0])
    final = evaluate_cross_layout_vlm(
        aircraft_a,
        aircraft_b,
        alpha_opt,
        cg_a=cg_a,
        cg_b=cg_b,
        flight_condition=flight_condition,
        variant=variant,
        seams=seams,
        xp=np,
        rcaide_context=context,
    )
    return {
        "variant": variant,
        "success": bool(result.success),
        "message": str(result.message),
        "morph_fraction": alpha_opt,
        "objective_negative_CL_over_CDi": float(result.fun),
        "gradient_at_solution": float(np.asarray(result.jac).reshape(-1)[0]),
        "iterations": int(result.nit),
        "function_evaluations": int(result.nfev),
        "aerodynamic_coefficients": {
            "CLift": float(final["CLift"]),
            "CDrag_induced": float(final["CDrag_induced"]),
            "CM": float(final["CM"]),
            "CL_over_CDi": float(final["CL_over_CDi"]),
        },
        "reference_quantities": {
            "area_m2": float(final["reference_area"]),
            "span_m": float(final["reference_span"]),
            "chord_m": float(final["reference_chord"]),
            "panel_count": int(final["panel_count"]),
        },
    }
