#!/usr/bin/env python
"""Run native RCAIDE missions with the whole-vehicle morphed VLM lattice injected."""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--morph-fractions",
        nargs="+",
        type=float,
        default=[0.5],
        help="Mission morph fractions to evaluate (default: only the 50% transition).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "validation-results" / "morphed-geometry-native-mission.json",
        help="Path for the machine-readable mission integration report.",
    )
    args = parser.parse_args()
    morph_fractions = tuple(float(value) for value in args.morph_fractions)
    if (
        not morph_fractions
        or any(not np.isfinite(value) or value < 0.0 or value > 1.0 for value in morph_fractions)
        or len({f"{value:.2f}" for value in morph_fractions}) != len(morph_fractions)
    ):
        raise SystemExit("--morph-fractions must contain unique finite values between 0 and 1.")

    sys.path[:0] = [str(root), str(root / "upstream" / "RCAIDE_LEADS")]

    from RCAIDE.Library.Methods.Geometry.Planform.wing_planform import wing_planform
    from cross_layout_morphing.adapters.rcaide_mission_morph import (
        MorphedControlSurfaceMode,
        install_morphed_vlm_on_mission,
    )
    from cross_layout_morphing.reference_cases.control_surface_transition import (
        build_737_bwb_elevator_morph_basis,
    )
    from cross_layout_morphing.rcaide_mission import (
        build_standard_climb_cruise_descent_mission,
        build_vehicle_analyses,
        extract_sequential_mission_metrics,
        sequential_mission_converged,
    )
    from cross_layout_morphing.reference_cases.mission_transition import (
        build_planform_transition_vehicle,
    )
    from cross_layout_morphing.reference_cases.whole_vehicle_transition import (
        build_737_bwb_whole_vehicle_transition,
        whole_vehicle_vlm_patch_order,
    )

    altitude = 10_668.0
    air_speed = 230.412
    distance = 1_852_000.0
    payload = 16_000.0
    mach = 0.78
    panel_order = whole_vehicle_vlm_patch_order()

    vehicle_737_module = importlib.import_module("VnV.Vehicles.Boeing_737")
    vehicle_bwb_module = importlib.import_module("VnV.Vehicles.BWB")
    reference_737 = vehicle_737_module.vehicle_setup()
    reference_bwb = vehicle_bwb_module.vehicle_setup()
    for vehicle in (reference_737, reference_bwb):
        for wing in vehicle.wings:
            wing_planform(wing)
            for control in wing.control_surfaces:
                control.deflection = 0.0
                if hasattr(control, "secondary_deflection"):
                    control.secondary_deflection = 0.0

    transition = build_737_bwb_whole_vehicle_transition(
        reference_737, reference_bwb,
        n_spanwise_panels=12, n_chordwise_panels=4,
    )
    elevator_basis = build_737_bwb_elevator_morph_basis(
        reference_737, reference_bwb, transition,
        n_spanwise_panels=12, n_chordwise_panels=4,
    )
    elevator_mode = MorphedControlSurfaceMode(
        "elevator", elevator_basis,
        "horizontal_stabilizer", "elevator",
        "main_wing", "elevator",
    )

    def make_carrier(alpha):
        if alpha == 0.0:
            vehicle = deepcopy(reference_737)
        elif alpha == 1.0:
            vehicle = deepcopy(reference_bwb)
        else:
            vehicle = build_planform_transition_vehicle(
                deepcopy(reference_737), deepcopy(reference_bwb),
                fraction=alpha,
            )
            vehicle.reference_span = (
                (1.0 - alpha) * float(reference_737.reference_span)
                + alpha * float(reference_bwb.reference_span)
            )
            vehicle.reference_chord = (
                (1.0 - alpha) * float(reference_737.reference_chord)
                + alpha * float(reference_bwb.reference_chord)
            )
        vehicle.reference_area = (
            (1.0 - alpha) * float(reference_737.reference_area)
            + alpha * float(reference_bwb.reference_area)
        )
        vehicle.mass_properties.payload = payload
        max_fuel = float(getattr(vehicle.mass_properties, "max_fuel", 0.0) or 0.0)
        if np.isfinite(max_fuel) and max_fuel > 0.0:
            vehicle.mass_properties.fuel = 0.85 * max_fuel
        for wing in vehicle.wings:
            wing_planform(wing)
        return vehicle

    report = {
        "upstream_vehicle_models": ["VnV.Vehicles.Boeing_737", "VnV.Vehicles.BWB"],
        "requested_morph_fractions": list(morph_fractions),
        "mission_definition": {
            "profile_segments": ["climb", "cruise", "descent"],
            "altitude_m": altitude,
            "true_airspeed_m_s": air_speed,
            "cruise_distance_m": distance,
            "payload_kg": payload,
            "mach_reference": mach,
            "number_of_control_points": 3,
            "pitch_moment_trim": True,
            "residual_tolerance": 1.0e-5,
        },
        "morph_fractions": {},
        "integration_scope": {
            "native_mission": True,
            "native_vlm_solver": True,
            "activation_aware_circulation": True,
            "morphed_control_surface_displacement": True,
            "native_pitch_moment_trim": True,
            "morphed_neutral_point": True,
            "carrier_vehicle_supplies": [
                "mass and inertia", "propulsion and fuel", "reference dimensions",
                "parasite drag geometry", "NACA fuselage stability correction",
            ],
            "not_claimed": [
                "full-thickness OML morph", "morphed structural mass model",
                "morphed propulsion/fuel-tank topology", "validated dispatch performance",
            ],
        },
    }

    for alpha in morph_fractions:
        vehicle = make_carrier(alpha)
        layout = "bwb" if alpha == 1.0 else "transport"
        analyses = build_vehicle_analyses(
            vehicle,
            layout=layout,
            mach=mach,
            spanwise_panels=12,
            chordwise_panels=4,
            compute_center_of_gravity=True,
            update_max_fuel_capacity=(alpha != 0.5),
            compute_moments_of_inertia=True,
        )
        mission = build_standard_climb_cruise_descent_mission(
            vehicle,
            analyses,
            altitude=altitude,
            air_speed=air_speed,
            cruise_distance=distance,
            solver_tolerance=1.0e-6,
            number_of_control_points=3,
            mission_tag=f"morphed_geometry_mission_{alpha:.2f}",
            pitch_moment_trim=True,
            elevator_trim_guess_degrees=0.0,
        )
        installation = install_morphed_vlm_on_mission(
            mission,
            transition,
            alpha,
            patch_order=panel_order,
            patch_stability=True,
            control_surface_modes={"elevator": elevator_mode},
        )
        result = mission.evaluate()
        if result is None:
            result = mission
        converged = sequential_mission_converged(
            result, residual_tolerance=1.0e-5,
            require_pitch_moment_trim=True,
        )
        metrics = extract_sequential_mission_metrics(
            result, vehicle, control_surface_tags=("elevator",)
        )
        if not converged:
            diagnostic = {
                "failed_morph_fraction": alpha,
                "mission_metrics": metrics,
                "morphed_control_command_samples": len(installation.control_command_history),
                "morphed_control_command_abs_max": {
                    name: max(
                        (abs(float(item.get(name, 0.0)))
                         for item in installation.control_command_history),
                        default=0.0,
                    )
                    for name in ("elevator",)
                },
                "mission_condition_command_abs_max": {
                    name: max(
                        (abs(float(item.get(name, 0.0)))
                         for item in installation.control_command_history
                         if float(item.get("__primary_conditions__", 0.0)) > 0.5),
                        default=0.0,
                    )
                    for name in ("elevator",)
                },
            }
            print(json.dumps(diagnostic, indent=2, sort_keys=True, allow_nan=False))
            raise RuntimeError(
                f"Native RCAIDE force/pitch-moment Mission failed at morph fraction {alpha:.2f}."
            )
        if installation.aerodynamic_vlm_calls < 1:
            raise AssertionError("Native Mission did not call the installed morphed aerodynamic VLM.")
        if installation.stability_vlm_calls < 1:
            raise AssertionError("Native Mission did not call the installed morphed stability VLM.")
        report["morph_fractions"][f"{alpha:.2f}"] = {
            "mission_converged": bool(converged),
            "aerodynamic_vlm_calls": installation.aerodynamic_vlm_calls,
            "stability_vlm_calls": installation.stability_vlm_calls,
            "aerodynamic_analysis_count": installation.aerodynamic_analysis_count,
            "stability_analysis_count": installation.stability_analysis_count,
            "active_patch_weights": dict(installation.patch_activation_weights),
            "morphed_control_command_samples": len(installation.control_command_history),
            "morphed_control_command_abs_max": {
                name: max(
                    (abs(float(item.get(name, 0.0)))
                     for item in installation.control_command_history),
                    default=0.0,
                )
                for name in ("elevator",)
            },
            "mission_condition_command_abs_max": {
                name: max(
                    (abs(float(item.get(name, 0.0)))
                     for item in installation.control_command_history
                     if float(item.get("__primary_conditions__", 0.0)) > 0.5),
                    default=0.0,
                )
                for name in ("elevator",)
            },
            "metrics": metrics,
        }

    serialized = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
