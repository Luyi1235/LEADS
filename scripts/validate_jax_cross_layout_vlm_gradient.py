"""Verify JAX gradients through the complete cross-layout RCAIDE VLM path.

This checks derivatives of native RCAIDE VLM coefficients with respect to the
layout morph fraction for both the raw linear geometry and the C1-projected
geometry. JAX forward derivatives are compared with central differences of
the NumPy path at a fixed subsonic flight condition.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np


def _load_vehicle(module_name: str):
    return importlib.import_module(module_name).vehicle_setup()


def _cg(vehicle):
    value = np.asarray(vehicle.mass_properties.center_of_gravity, dtype=float)
    return value.reshape(-1, 3)[0]


def _settings(Data):
    settings = Data()
    settings.leading_edge_suction_multiplier = 1.0
    settings.use_VORLAX_matrix_calculation = False
    settings.use_surrogate = False
    settings.horizontal_tail_dynamic_pressure_ratio = 1.0
    return settings


def _conditions(Data, alpha_deg, mach, velocity):
    conditions = Data()
    conditions.aerodynamics = Data()
    conditions.aerodynamics.angles = Data()
    conditions.aerodynamics.angles.alpha = np.array([[np.deg2rad(alpha_deg)]])
    conditions.aerodynamics.angles.beta = np.zeros((1, 1))
    conditions.freestream = Data()
    conditions.freestream.mach_number = np.array([[mach]], dtype=float)
    conditions.freestream.velocity = np.array([[velocity]], dtype=float)
    conditions.static_stability = Data()
    conditions.static_stability.pitch_rate = np.zeros((1, 1))
    conditions.static_stability.roll_rate = np.zeros((1, 1))
    conditions.static_stability.yaw_rate = np.zeros((1, 1))
    return conditions


def _geometry_and_distribution(
    Data,
    aircraft,
    point_arrays,
    cg,
    xp,
):
    from cross_layout_morphing.adapters import sectioned_aircraft_to_vlm_distribution

    vd = sectioned_aircraft_to_vlm_distribution(
        aircraft, point_arrays, n_cases=1, xp=xp
    )
    patch_areas = vd.wing_areas[0]
    reference_area = xp.sum(patch_areas)
    all_points = xp.concatenate(
        [xp.reshape(point_arrays[key], (-1, 3)) for key in aircraft.patch_ids],
        axis=0,
    )
    y_extent = xp.max(all_points[:, 1]) - xp.min(all_points[:, 1])
    reference_chord = reference_area / y_extent

    geometry = Data()
    geometry.reference_area = reference_area
    geometry.reference_span = y_extent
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


def main() -> int:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    root = Path(__file__).resolve().parents[1]
    upstream = root / "upstream" / "RCAIDE_LEADS"
    if not (upstream / "RCAIDE").is_dir():
        raise SystemExit(
            "RCAIDE submodule is missing. Run "
            "'git submodule update --init --recursive' from the repository root."
        )
    sys.path.insert(0, str(upstream))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from RCAIDE.Framework.Core import Data
    from RCAIDE.Library.Methods.Geometry.Planform.wing_planform import wing_planform
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM import VLM
    from cross_layout_morphing.geometry.aircraft import morph_aircraft_points
    from cross_layout_morphing.geometry.continuity import c1_constrained_morph_points
    from cross_layout_morphing.reference_cases import (
        build_737_bwb_patch_seams,
        build_737_bwb_reference_pair,
    )

    vehicle_737 = _load_vehicle("VnV.Vehicles.Boeing_737")
    vehicle_bwb = _load_vehicle("VnV.Vehicles.BWB")
    for vehicle in (vehicle_737, vehicle_bwb):
        for wing in vehicle.wings:
            wing_planform(wing)

    aircraft_737, aircraft_bwb, metadata = build_737_bwb_reference_pair(
        vehicle_737, vehicle_bwb
    )
    del metadata

    alpha_reference = 0.5
    finite_difference_step = 1.0e-5
    seams = build_737_bwb_patch_seams(
        aircraft_737, aircraft_bwb, alpha_reference
    )
    settings = _settings(Data)
    conditions = _conditions(
        Data,
        alpha_deg=3.0,
        mach=0.30,
        velocity=0.30 * 340.0,
    )
    cg_737 = _cg(vehicle_737)
    cg_bwb = _cg(vehicle_bwb)

    def outputs(alpha, variant, xp):
        if variant == "linear":
            point_arrays = morph_aircraft_points(
                aircraft_737, aircraft_bwb, alpha, xp=xp
            )
        elif variant == "c1_constrained":
            point_arrays = c1_constrained_morph_points(
                aircraft_737, aircraft_bwb, seams, alpha, xp=xp
            )
        else:
            raise ValueError(f"Unknown geometry variant: {variant}")

        cg = (
            (1.0 - alpha) * xp.asarray(cg_737)
            + alpha * xp.asarray(cg_bwb)
        )
        geometry, vd = _geometry_and_distribution(
            Data, aircraft_737, point_arrays, cg, xp
        )
        results = VLM(conditions, settings, geometry, VD=vd)
        lift = results.CLift[0, 0]
        drag = results.CDrag_induced[0, 0]
        moment = results.CM[0, 0]
        lift_to_drag = lift / (drag + 1.0e-12)
        return xp.stack((lift, drag, moment, lift_to_drag))

    reports = {}
    for variant in ("linear", "c1_constrained"):
        jax_function = lambda alpha: outputs(alpha, variant, jnp)
        jax_values = np.asarray(jax_function(alpha_reference), dtype=float)
        jax_derivatives = np.asarray(
            jax.jacfwd(jax_function)(jnp.asarray(alpha_reference)),
            dtype=float,
        )

        def numpy_function(alpha):
            return np.asarray(outputs(float(alpha), variant, np), dtype=float)

        plus = numpy_function(alpha_reference + finite_difference_step)
        minus = numpy_function(alpha_reference - finite_difference_step)
        finite_difference = (plus - minus) / (2.0 * finite_difference_step)
        absolute_error = np.abs(jax_derivatives - finite_difference)
        relative_error = absolute_error / np.maximum(
            np.abs(finite_difference), 1.0e-6
        )
        if not np.all(np.isfinite(jax_values)):
            raise RuntimeError(f"Non-finite JAX VLM values for {variant}.")
        if not np.all(np.isfinite(jax_derivatives)):
            raise RuntimeError(f"Non-finite JAX VLM gradients for {variant}.")
        if float(np.max(relative_error)) > 5.0e-2:
            raise RuntimeError(
                f"JAX/finite-difference gradient mismatch for {variant}: "
                f"{relative_error}"
            )
        reports[variant] = {
            "outputs": {
                "CLift": float(jax_values[0]),
                "CDrag_induced": float(jax_values[1]),
                "CM": float(jax_values[2]),
                "CL_over_CDi": float(jax_values[3]),
            },
            "jax_derivatives_wrt_morph_fraction": {
                "dCLift_dalpha": float(jax_derivatives[0]),
                "dCDrag_induced_dalpha": float(jax_derivatives[1]),
                "dCM_dalpha": float(jax_derivatives[2]),
                "dCL_over_CDi_dalpha": float(jax_derivatives[3]),
            },
            "central_finite_difference": {
                "dCLift_dalpha": float(finite_difference[0]),
                "dCDrag_induced_dalpha": float(finite_difference[1]),
                "dCM_dalpha": float(finite_difference[2]),
                "dCL_over_CDi_dalpha": float(finite_difference[3]),
            },
            "maximum_relative_gradient_error": float(np.max(relative_error)),
        }

    print(json.dumps({
        "solver": "pinned RCAIDE native VLM with JAX differentiation",
        "morph_fraction": alpha_reference,
        "finite_difference_step": finite_difference_step,
        "flight_condition": {
            "angle_of_attack_deg": 3.0,
            "mach": 0.30,
            "velocity_m_s": 0.30 * 340.0,
        },
        "variants": reports,
        "interpretation": (
            "This validates local derivatives through the fixed-topology "
            "four-patch VLM morph path at one subsonic condition. It is not "
            "a trimmed-aircraft or mission-level optimization result."
        ),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
