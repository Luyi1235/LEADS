"""Validate a differentiable 737 elevator to BWB elevon mode through native VLM."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np


def _cg(vehicle):
    return np.asarray(vehicle.mass_properties.center_of_gravity, dtype=float).reshape(-1, 3)[0]


def _reference(vehicle):
    wing = vehicle.wings["main_wing"]
    area = float(vehicle.reference_area)
    span = float(wing.spans.projected)
    return area, span, area / span


def _conditions(Data):
    conditions = Data()
    conditions.aerodynamics = Data()
    conditions.aerodynamics.angles = Data()
    conditions.aerodynamics.angles.alpha = np.array([[np.deg2rad(3.0)]])
    conditions.aerodynamics.angles.beta = np.zeros((1, 1))
    conditions.freestream = Data()
    conditions.freestream.mach_number = np.array([[0.30]])
    conditions.freestream.velocity = np.array([[102.0]])
    conditions.static_stability = Data()
    conditions.static_stability.pitch_rate = np.zeros((1, 1))
    conditions.static_stability.roll_rate = np.zeros((1, 1))
    conditions.static_stability.yaw_rate = np.zeros((1, 1))
    return conditions


def _settings(Data):
    settings = Data()
    settings.leading_edge_suction_multiplier = 1.0
    settings.use_VORLAX_matrix_calculation = False
    settings.use_surrogate = False
    settings.horizontal_tail_dynamic_pressure_ratio = 1.0
    return settings


def main():
    root = Path(__file__).resolve().parents[1]
    upstream = root / "upstream" / "RCAIDE_LEADS"
    if not (upstream / "RCAIDE").is_dir():
        raise SystemExit("RCAIDE submodule is missing; initialize recursive submodules first.")
    sys.path[:0] = [str(root), str(upstream)]

    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)

    from RCAIDE.Framework.Core import Data
    from RCAIDE.Library.Methods.Geometry.Planform.wing_planform import wing_planform
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM import VLM
    from cross_layout_morphing.adapters import make_activation_aware_native_rcaide_vlm_objective
    from cross_layout_morphing.optimization import MorphOptimizationProblem
    from cross_layout_morphing.reference_cases import (
        build_737_bwb_whole_vehicle_transition,
        build_737_bwb_elevator_morph_basis,
        whole_vehicle_vlm_patch_order,
    )

    vehicle_737 = importlib.import_module("VnV.Vehicles.Boeing_737").vehicle_setup()
    vehicle_bwb = importlib.import_module("VnV.Vehicles.BWB").vehicle_setup()
    for vehicle in (vehicle_737, vehicle_bwb):
        for wing in vehicle.wings:
            wing_planform(wing)

    n_spanwise, n_chordwise = 8, 4
    transition = build_737_bwb_whole_vehicle_transition(
        vehicle_737, vehicle_bwb,
        n_spanwise_panels=n_spanwise, n_chordwise_panels=n_chordwise,
    )
    control_basis = build_737_bwb_elevator_morph_basis(
        vehicle_737, vehicle_bwb, transition,
        source_wing_tag="horizontal_stabilizer",
        target_wing_tag="main_wing",
        control_surface_tag="elevator",
        perturbation_degrees=1.0,
        n_spanwise_panels=n_spanwise,
        n_chordwise_panels=n_chordwise,
    )
    patch_order = whole_vehicle_vlm_patch_order()
    if set(control_basis.patch_ids) != set(patch_order):
        raise AssertionError("Control basis does not cover the canonical whole-vehicle patch set.")

    source_tail_norm = float(np.linalg.norm(control_basis.source_modes["horizontal_tail:positive"]))
    source_main_norm = float(np.linalg.norm(control_basis.source_modes["main:positive"]))
    target_main_norm = float(np.linalg.norm(control_basis.target_modes["main:positive"]))
    if source_tail_norm <= 0.0 or source_main_norm > 1.e-12 or target_main_norm <= 0.0:
        raise AssertionError("Elevator basis is not mapped from 737 tail to BWB main wing.")

    conditions = _conditions(Data)
    settings = _settings(Data)
    ref_a, ref_b = _reference(vehicle_737), _reference(vehicle_bwb)
    cg_a, cg_b = _cg(vehicle_737), _cg(vehicle_bwb)

    def activation_provider(design, xp):
        return transition.evaluate(xp.asarray(design)[0], xp=xp).activation_weights

    def reference_provider(design, xp, distribution):
        alpha = xp.asarray(design)[0]
        return tuple(a + alpha * (b - a) for a, b in zip(ref_a, ref_b))

    def scalarizer(result, design):
        cl = result.CLift[0, 0]
        cdi = result.CDrag_induced[0, 0]
        cm = result.CM[0, 0]
        return cdi + 0.5 * (cl - 0.40) ** 2 + 0.10 * cm ** 2

    aero_objective = make_activation_aware_native_rcaide_vlm_objective(
        patch_activation_provider=activation_provider,
        patch_ids=patch_order,
        center_of_gravity_a=cg_a,
        center_of_gravity_b=cg_b,
        conditions=conditions,
        settings=settings,
        scalarizer=scalarizer,
        aircraft_geometry=transition.source,
        reference_geometry_provider=reference_provider,
        Data=Data,
        vlm_solver=VLM,
    )
    problem = MorphOptimizationProblem(
        transition.source,
        transition.target,
        aero_objective,
        patch_order=patch_order,
        shape_mode_provider=control_basis,
        n_shape_modes=control_basis.n_modes,
        coefficient_bounds=(-np.deg2rad(5.0), np.deg2rad(5.0)),
        mode_regularization_weights=1.0,
        shape_regularization_weight=1.e-4,
        initial_alpha=0.5,
        enforce_c0=False,
    )

    def objective(design):
        return problem.objective(design, xp=jnp)

    design = jnp.asarray([0.47, np.deg2rad(2.0)])
    components = problem.objective_components(design, xp=jnp)
    automatic = np.asarray(jax.jit(jax.grad(objective))(design))
    steps = (1.e-3, 1.e-4)
    finite = []
    for index, step in enumerate(steps):
        direction = jnp.zeros((2,)).at[index].set(step)
        finite.append(float(
            (objective(design + direction) - objective(design - direction))
            / (2.0 * step)
        ))
    finite = np.asarray(finite)
    error = np.abs(automatic - finite)
    np.testing.assert_allclose(automatic, finite, rtol=5.e-2, atol=5.e-4)

    source_points, _ = problem.geometry_points(
        np.asarray([0.0, np.deg2rad(2.0)]), xp=np
    )
    target_points, _ = problem.geometry_points(
        np.asarray([1.0, np.deg2rad(2.0)]), xp=np
    )
    source_tail_motion = float(np.linalg.norm(
        source_points["horizontal_tail:positive"]
        - transition.source.patches["horizontal_tail:positive"].surface.points
    ))
    source_main_motion = float(np.linalg.norm(
        source_points["main:positive"]
        - transition.source.patches["main:positive"].surface.points
    ))
    target_main_motion = float(np.linalg.norm(
        target_points["main:positive"]
        - transition.target.patches["main:positive"].surface.points
    ))
    if source_tail_motion <= 0.0 or source_main_motion > 1.e-12 or target_main_motion <= 0.0:
        raise AssertionError("Endpoint control-mode localization check failed.")

    print(json.dumps({
        "mode": control_basis.name,
        "mode_units": "metres per radian",
        "perturbation_degrees": 1.0,
        "source_basis_norms": {
            "737_horizontal_tail_positive": source_tail_norm,
            "737_main_wing_positive": source_main_norm,
        },
        "target_basis_norms": {
            "BWB_main_wing_positive": target_main_norm,
        },
        "endpoint_localization_at_2deg": {
            "737_tail_motion_norm": source_tail_motion,
            "737_main_wing_motion_norm": source_main_motion,
            "BWB_main_wing_motion_norm": target_main_motion,
        },
        "design": [float(x) for x in np.asarray(design)],
        "objective": float(components["total"]),
        "aerodynamic_term": float(components["aerodynamic"]),
        "jax_gradient": automatic.tolist(),
        "finite_difference_gradient": finite.tolist(),
        "gradient_absolute_error": error.tolist(),
        "passed": True,
    }, indent=2))


if __name__ == "__main__":
    main()
