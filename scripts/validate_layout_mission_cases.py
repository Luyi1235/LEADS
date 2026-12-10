#!/usr/bin/env python
"""Run standardized native RCAIDE climb/cruise/descent missions for the 737, transition and BWB.

Each flight segment solves throttle and pitch angle for force equilibrium.
Elevator deflection is held at its reference value and the pitching-moment
coefficient/static margin are reported as optimization-ready outputs. The
joint optimizer later promotes pitching moment, static margin, control limits,
weight, CG and fuel reserve to explicit constraints.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "RCAIDE_LEADS"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(UPSTREAM))

from cross_layout_morphing.mission import RCAIDEMissionEvaluator
from cross_layout_morphing.rcaide_mission import (
    build_standard_climb_cruise_descent_mission,
    build_vehicle_analyses,
    sequential_mission_converged,
    extract_sequential_mission_metrics,
    configure_symmetric_elevons,
    set_control_surface_deflections,
)
from cross_layout_morphing.reference_cases.mission_transition import (
    build_planform_transition_vehicle,
)


ALTITUDE_M = 10_668.0
AIR_SPEED_M_S = 230.412
DISTANCE_M = 1_852_000.0
COMMON_PAYLOAD_KG = 16_000.0
CRUISE_MACH = 0.78


def _reference_vehicle_factories():
    vehicle_737_module = importlib.import_module("VnV.Vehicles.Boeing_737")
    vehicle_bwb_module = importlib.import_module("VnV.Vehicles.BWB")

    def vehicle_737():
        vehicle = vehicle_737_module.vehicle_setup()
        vehicle.mass_properties.payload = COMMON_PAYLOAD_KG
        max_fuel = float(getattr(vehicle.mass_properties, "max_fuel", 0.0) or 0.0)
        if np.isfinite(max_fuel) and max_fuel > 0.0:
            # Start with a realistic dispatch load; zero fuel made every
            # fuel-reserve constraint fail before the mission even started.
            vehicle.mass_properties.fuel = 0.85 * max_fuel
        return vehicle

    def vehicle_bwb(commands=None):
        vehicle = vehicle_bwb_module.vehicle_setup()
        vehicle.mass_properties.payload = COMMON_PAYLOAD_KG
        max_fuel = float(getattr(vehicle.mass_properties, "max_fuel", 0.0) or 0.0)
        if np.isfinite(max_fuel) and max_fuel > 0.0:
            vehicle.mass_properties.fuel = 0.85 * max_fuel
        configure_symmetric_elevons(
            vehicle,
            wing_tag="main_wing",
            surface_tags=("aileron",),
        )
        set_control_surface_deflections(
            vehicle,
            {"elevator": 0.0, "flap": 0.0, "aileron": 0.0}
            if commands is None else commands,
            wing_tag="main_wing",
        )
        return vehicle

    def transition():
        return build_planform_transition_vehicle(
            vehicle_737(), vehicle_bwb(), fraction=0.5
        )

    return vehicle_737, transition, vehicle_bwb


def _make_evaluator(
    vehicle_factory,
    *,
    layout: str,
    case_name: str,
    update_max_fuel_capacity: bool,
    control_surface_tags: tuple[str, ...] = ("elevator",),
    expected_control_commands=None,
    expected_control_commands_by_segment=None,
    control_commands_by_segment=None,
    pitch_moment_trim: bool = False,
):
    def vehicle_builder(design):
        del design
        return vehicle_factory()

    def analyses_builder(vehicle, design):
        del design
        return build_vehicle_analyses(
            vehicle,
            layout=layout,
            mach=CRUISE_MACH,
            spanwise_panels=12,
            chordwise_panels=4,
            compute_center_of_gravity=True,
            update_max_fuel_capacity=update_max_fuel_capacity,
            compute_moments_of_inertia=pitch_moment_trim,
        )

    def mission_builder(vehicle, analyses, design):
        altitude, air_speed, distance = np.asarray(design, dtype=float)
        return build_standard_climb_cruise_descent_mission(
            vehicle,
            analyses,
            altitude=float(altitude),
            air_speed=float(air_speed),
            cruise_distance=float(distance),
            solver_tolerance=1.0e-6,
            number_of_control_points=5,
            mission_tag=f"{case_name}_standardized_climb_cruise_descent",
            pitch_moment_trim=pitch_moment_trim,
            control_commands_by_segment=control_commands_by_segment,
        )

    def metrics_extractor(mission_result, vehicle, design):
        return extract_sequential_mission_metrics(
            mission_result,
            vehicle,
            design,
            control_surface_tags=control_surface_tags,
            control_condition_names={"aileron": "elevon"} if layout == "bwb" else None,
            expected_control_commands=expected_control_commands,
            expected_control_commands_by_segment=expected_control_commands_by_segment,
        )

    return RCAIDEMissionEvaluator(
        vehicle_builder=vehicle_builder,
        analyses_builder=analyses_builder,
        mission_builder=mission_builder,
        metrics_extractor=metrics_extractor,
        convergence_checker=lambda result: sequential_mission_converged(
            result,
            residual_tolerance=1.0e-5,
            require_pitch_moment_trim=pitch_moment_trim,
            moment_residual_tolerance=1.0e-5,
        ),
    )


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pitch-moment-trim",
        action="store_true",
        help="Close moment_y=0 as an inner RCAIDE Mission residual in every flight segment.",
    )
    args = parser.parse_args()
    factories = _reference_vehicle_factories()
    mission_design = np.asarray(
        [ALTITUDE_M, AIR_SPEED_M_S, DISTANCE_M], dtype=float
    )
    cases = (
        ("737", factories[0], "transport", True, ("elevator",)),
        ("transition_50pct", factories[1], "transport", False, ("elevator",)),
        ("BWB", factories[2], "bwb", True, ("elevator", "flap", "aileron")),
    )

    reports = {}
    for name, factory, layout, update_max_fuel_capacity, control_surface_tags in cases:
        evaluator = _make_evaluator(
            factory,
            layout=layout,
            case_name=name,
            update_max_fuel_capacity=update_max_fuel_capacity,
            control_surface_tags=control_surface_tags,
            pitch_moment_trim=args.pitch_moment_trim,
        )
        evaluation = evaluator.evaluate(mission_design)
        if evaluation.converged is not True:
            raise RuntimeError(
                f"{name} RCAIDE climb/cruise/descent mission did not converge; "
                f"force residuals or mission solver require investigation."
            )
        reports[name] = {
            "mission_converged": evaluation.converged,
            "pitch_moment_trim_enabled": args.pitch_moment_trim,
            "pitch_control_surfaces": list(control_surface_tags),
            "mission_definition": {
                "altitude_m": ALTITUDE_M,
                "true_airspeed_m_s": AIR_SPEED_M_S,
                "cruise_distance_m": DISTANCE_M,
                "profile_segments": ["climb", "cruise", "descent"],
                "climb_rate_m_s": 6.0,
                "descent_rate_m_s": 5.0,
                "payload_kg": COMMON_PAYLOAD_KG,
                "mach_reference": CRUISE_MACH,
            },
            "metrics": dict(evaluation.metrics),
        }

    # Probe every channel at a different nonzero command only in fixed-control
    # mode. In inner pitch-trim mode the elevator is intentionally an unknown.
    if not args.pitch_moment_trim:
        commands = dict(zip(("elevator", "flap", "aileron"), np.deg2rad([2.0, 1.0, -3.0])))
        probe = _make_evaluator(
            lambda: factories[2](commands),
            layout="bwb",
            case_name="BWB_nonzero_pitch_controls",
            update_max_fuel_capacity=True,
            control_surface_tags=tuple(commands),
            expected_control_commands=commands,
        ).evaluate(mission_design)
        if probe.converged is not True:
            raise RuntimeError("BWB nonzero control mission did not converge.")
        cm_change = (probe.metrics["pitch_moment_coefficient"]
                     - reports["BWB"]["metrics"]["pitch_moment_coefficient"])
        if abs(cm_change) < 1.0e-5:
            raise AssertionError("BWB nonzero pitch controls produced no detectable CM response.")
        reports["BWB_nonzero_pitch_controls"] = {
            "mission_converged": probe.converged,
            "commands_rad": {tag: float(value) for tag, value in commands.items()},
            "cruise_cm_change": cm_change,
            "metrics": dict(probe.metrics),
        }

    # Small, distinct commands isolate the Config-to-Mission plumbing
    # without turning this integration probe into a high-lift cruise study.
    segment_commands = {
        "climb": {"flap": float(np.deg2rad(0.5))},
        "cruise": {"flap": float(np.deg2rad(1.0))},
        "descent": {"flap": float(np.deg2rad(0.25))},
    }
    scheduled_probe = _make_evaluator(
        lambda: factories[2](),
        layout="bwb",
        case_name="BWB_segment_scheduled_controls",
        update_max_fuel_capacity=True,
        control_surface_tags=("elevator", "flap", "aileron"),
        expected_control_commands_by_segment=segment_commands,
        control_commands_by_segment=segment_commands,
        # Keep this plumbing check separate from the already-validated
        # pitch-moment trim solve, so any failure identifies Config injection.
        pitch_moment_trim=False,
    ).evaluate(mission_design)
    if scheduled_probe.converged is not True:
        raise RuntimeError("BWB segment-specific control configuration Mission did not converge.")
    measured_flap_commands = {
        tag: float(scheduled_probe.metrics[f"{tag}_flap_deflection_rad"])
        for tag in segment_commands
    }
    for tag, command in segment_commands.items():
        if not np.isclose(
            measured_flap_commands[tag], command["flap"], rtol=0.0, atol=1.0e-8
        ):
            raise AssertionError(
                f"{tag} flap command was not applied by the RCAIDE segment configuration."
            )
    reports["BWB_segment_scheduled_controls"] = {
        "mission_converged": scheduled_probe.converged,
        "commands_by_segment_rad": {
            tag: {name: float(value) for name, value in commands.items()}
            for tag, commands in segment_commands.items()
        },
        "measured_flap_deflection_by_segment_rad": measured_flap_commands,
        "pitch_moment_trim_enabled": False,
        "inner_pitch_trim_tested_separately": args.pitch_moment_trim,
        "metrics": dict(scheduled_probe.metrics),
    }

    print(json.dumps(reports, indent=2, sort_keys=True, allow_nan=False))
    return reports


if __name__ == "__main__":
    main()
