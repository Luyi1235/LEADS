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

from cross_layout_morphing.control_allocation import (
    allocate_mission_segment_commands,
    build_native_vlm_schedule_from_missions,
)
from cross_layout_morphing.mission import RCAIDEMissionEvaluator
from cross_layout_morphing.trim_diagnostics import diagnose_mission_trim
from cross_layout_morphing.mass_properties import extract_rcaide_mass_inventory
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
    vehicle_capture: dict | None = None,
):
    def vehicle_builder(design):
        del design
        vehicle = vehicle_factory()
        if vehicle_capture is not None:
            vehicle_capture["vehicle"] = vehicle
        return vehicle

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
            compute_moments_of_inertia=(
                pitch_moment_trim or vehicle_capture is not None
            ),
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


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pitch-moment-trim",
        action="store_true",
        help="Close moment_y=0 as an inner RCAIDE Mission residual in every flight segment.",
    )
    parser.add_argument(
        "--export-mass-inventories",
        action="store_true",
        help="Export native component mass/CG/inertia inventories for 737, transition and BWB.",
    )
    parser.add_argument(
        "--mass-inventory-only",
        action="store_true",
        help="Run only the three layout missions, skipping control-allocation probes. Combine with --export-mass-inventories to export component inventories.",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=None,
        help="Optional path to save the final machine-readable JSON report.",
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
    mission_results = {}
    for name, factory, layout, update_max_fuel_capacity, control_surface_tags in cases:
        vehicle_capture = {} if args.export_mass_inventories else None
        evaluator = _make_evaluator(
            factory,
            layout=layout,
            case_name=name,
            update_max_fuel_capacity=update_max_fuel_capacity,
            control_surface_tags=control_surface_tags,
            pitch_moment_trim=args.pitch_moment_trim,
            vehicle_capture=vehicle_capture,
        )
        evaluation = evaluator.evaluate(mission_design)
        if evaluation.converged is not True:
            raise RuntimeError(
                f"{name} RCAIDE climb/cruise/descent mission did not converge; "
                f"force residuals or mission solver require investigation."
            )
        residual_tolerances = {"force_x": 1.0e-5, "force_z": 1.0e-5}
        trim_controls = ()
        if args.pitch_moment_trim:
            residual_tolerances["moment_y"] = 1.0e-5
            trim_controls = ("elevator",)
        trim_diagnostics = diagnose_mission_trim(
            evaluation.mission_result,
            segment_tags=("climb", "cruise", "descent"),
            residual_tolerances=residual_tolerances,
            control_names=trim_controls,
            require_solver_converged=True,
        )
        if not trim_diagnostics.passed:
            details = {
                segment.segment_tag: list(segment.issues)
                for segment in trim_diagnostics.segments
                if not segment.passed
            }
            raise RuntimeError(
                f"{name} Mission failed nodewise trim diagnostics: {details}"
            )
        trim_report = {
            "passed": trim_diagnostics.passed,
            "segments": {
                segment.segment_tag: {
                    "control_point_count": segment.control_point_count,
                    "solver_converged": segment.solver_converged,
                    "network_converged": segment.network_converged,
                    "residual_max_abs": dict(segment.residual_max_abs),
                    "residual_rms": dict(segment.residual_rms),
                    "control_min": dict(segment.control_min),
                    "control_max": dict(segment.control_max),
                    "control_bound_hits": dict(segment.control_bound_hits),
                    "control_bound_violations": dict(segment.control_bound_violations),
                    "issues": list(segment.issues),
                }
                for segment in trim_diagnostics.segments
            },
        }
        mission_results[name] = evaluation.mission_result
        if args.export_mass_inventories:
            captured_vehicle = vehicle_capture["vehicle"]
            inventory = extract_rcaide_mass_inventory(captured_vehicle)
            native_oew = getattr(captured_vehicle.mass_properties, "operating_empty", None)
            native_oew_cg = getattr(
                captured_vehicle.mass_properties, "operating_empty_center_of_gravity", None
            )
            native_oew_cg_array = (
                None if native_oew_cg is None else np.asarray(native_oew_cg, dtype=float)
            )
            inventory_cg = np.asarray(inventory.center_of_gravity_m, dtype=float)
            native_oew_cg_error = (
                None
                if native_oew_cg_array is None
                else float(np.linalg.norm(inventory_cg - native_oew_cg_array.reshape(3)))
            )
            if native_oew is None:
                raise RuntimeError(
                    f"{name} native RCAIDE OEW is unavailable; mass inventory parity cannot be checked."
                )
            mass_delta = float(inventory.operating_empty_mass_kg - float(native_oew))
            mass_tolerance = max(1.0e-6, 1.0e-9 * abs(float(native_oew)))
            if abs(mass_delta) > mass_tolerance:
                raise RuntimeError(
                    f"{name} mass inventory does not reproduce native RCAIDE OEW: "
                    f"delta={mass_delta:.9g} kg, tolerance={mass_tolerance:.9g} kg. "
                    "Check dynamic payload/fuel component preservation."
                )
            if native_oew_cg_array is None or native_oew_cg_error is None:
                raise RuntimeError(
                    f"{name} native RCAIDE OEW CG is unavailable; mass inventory parity cannot be checked."
                )
            cg_tolerance = 1.0e-6
            if native_oew_cg_error > cg_tolerance:
                raise RuntimeError(
                    f"{name} mass inventory CG does not reproduce native RCAIDE OEW CG: "
                    f"error={native_oew_cg_error:.9g} m, tolerance={cg_tolerance:.9g} m."
                )
            # RCAIDE's native vehicle MOI recursion includes dynamic components
            # (notably Cabin and Propellant descendants) that the OEW inventory
            # deliberately preserves outside operating-empty mass. Therefore
            # vehicle.mass_properties.moments_of_inertia.tensor is a full
            # vehicle/mission mass tensor, not an OEW-only reference tensor.
            # Comparing it directly to the OEW inventory would mix mass bases.
            native_vehicle_moi = getattr(
                getattr(captured_vehicle.mass_properties, "moments_of_inertia", None),
                "tensor",
                None,
            )
            native_vehicle_moi_array = (
                None if native_vehicle_moi is None
                else np.asarray(native_vehicle_moi, dtype=float).reshape(3, 3)
            )
            inventory_moi_array = np.asarray(inventory.inertia_tensor_kg_m2, dtype=float)
            if not np.all(np.isfinite(inventory_moi_array)):
                raise RuntimeError(f"{name} OEW inventory inertia contains non-finite values.")
            if native_vehicle_moi_array is not None and not np.all(np.isfinite(native_vehicle_moi_array)):
                raise RuntimeError(f"{name} native vehicle inertia contains non-finite values.")
            reports_mass_inventory = {
                "source_tag": inventory.source_tag,
                "preserve_component_paths": list(inventory.preserve_component_paths),
                "operating_empty_mass_kg": inventory.operating_empty_mass_kg,
                "native_operating_empty_mass_kg": (
                    None if native_oew is None else float(native_oew)
                ),
                "inventory_oew_mass_delta_kg": mass_delta,
                "inventory_oew_mass_tolerance_kg": mass_tolerance,
                "native_operating_empty_cg_m": (
                    None if native_oew_cg_array is None else native_oew_cg_array.reshape(3).tolist()
                ),
                "inventory_to_native_oew_cg_error_m": native_oew_cg_error,
                "inventory_to_native_oew_cg_tolerance_m": cg_tolerance,
                "inventory_oew_inertia_tensor_kg_m2": inventory_moi_array.tolist(),
                "native_vehicle_inertia_tensor_kg_m2": (
                    None if native_vehicle_moi_array is None else native_vehicle_moi_array.tolist()
                ),
                "inertia_comparison_status": (
                    "not_directly_comparable: native RCAIDE vehicle inertia includes "
                    "dynamic Cabin/Propellant components excluded from OEW inventory"
                ),
                "center_of_gravity_m": list(inventory.center_of_gravity_m),
                "inertia_tensor_kg_m2": [
                    list(row) for row in inventory.inertia_tensor_kg_m2
                ],
                "max_takeoff_mass_kg": inventory.max_takeoff_mass_kg,
                "max_payload_mass_kg": inventory.max_payload_mass_kg,
                "max_fuel_mass_kg": inventory.max_fuel_mass_kg,
                "elements": [
                    {
                        "path": element.tag,
                        "category": element.category,
                        "mass_kg": element.mass_kg,
                        "center_of_gravity_m": list(element.center_of_gravity_m),
                        "inertia_tensor_kg_m2": [
                            list(row) for row in element.inertia_tensor_kg_m2
                        ],
                    }
                    for element in inventory.elements
                ],
            }
        else:
            reports_mass_inventory = None
        reports[name] = {
            "mission_converged": evaluation.converged,
            "mass_inventory": reports_mass_inventory,
            "nodewise_trim_diagnostics": trim_report,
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

    if not args.mass_inventory_only:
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

        # Build one common two-actuator schedule from native RCAIDE derivative
        # histories across all three layout fractions, then allocate a separate
        # elevator/flap command vector for each BWB mission segment.
        native_schedule = build_native_vlm_schedule_from_missions(
            {
                0.0: mission_results["737"],
                0.5: mission_results["transition_50pct"],
                1.0: mission_results["BWB"],
            },
            {"elevator": "e", "flap": "f"},
            segment_tags=("climb", "cruise", "descent"),
            state_names=("layout_fraction", "mach", "alpha_rad", "cg_x_m"),
            neighbors=8,
        )
        bwb_reference_vehicle = factories[2]()
        segment_states = {}
        target_residuals = {}
        for segment_tag in ("climb", "cruise", "descent"):
            conditions = mission_results["BWB"].segments[segment_tag].conditions
            mach = np.asarray(conditions.freestream.mach_number, dtype=float).reshape(-1)
            alpha = np.asarray(conditions.aerodynamics.angles.alpha, dtype=float).reshape(-1)
            cg_x = np.asarray(
                conditions.weights.vehicle.global_center_of_gravity, dtype=float
            ).reshape((-1, 3))[:, 0]
            segment_states[segment_tag] = {
                "layout_fraction": 1.0,
                "mach": float(np.mean(mach)),
                "alpha_rad": float(np.mean(alpha)),
                "cg_x_m": float(np.mean(cg_x)),
            }
            q = np.asarray(conditions.freestream.dynamic_pressure, dtype=float).reshape(-1)
            mass = np.asarray(conditions.weights.vehicle.mass, dtype=float).reshape(-1)
            gravity = np.asarray(conditions.freestream.gravity, dtype=float).reshape(-1)
            cl = np.asarray(
                conditions.aerodynamics.coefficients.lift.total, dtype=float
            ).reshape(-1)
            cm = np.asarray(
                conditions.static_stability.coefficients.M, dtype=float
            ).reshape(-1)
            cl_required = mass * gravity / (
                np.maximum(q, 1.0) * float(bwb_reference_vehicle.reference_area)
            )
            # The schedule is a local linear correction around the converged
            # mission state, not a replacement for the exact force/moment solver.
            # Limit this smoke-test target to a small perturbation so the allocator
            # stays inside its declared actuator envelope.
            target_residuals[segment_tag] = np.clip(
                [
                    float(np.mean(cl_required - cl)),
                    float(-np.mean(cm)),
                ],
                -1.0e-3,
                1.0e-3,
            ).tolist()
        segment_commands = allocate_mission_segment_commands(
            native_schedule,
            segment_states,
            target_residuals,
            lower_bounds=[-float(np.deg2rad(1.0))] * 2,
            upper_bounds=[float(np.deg2rad(1.0))] * 2,
            regularization=1.0e-3,
        )
        print(json.dumps({
            "native_vlm_schedule_samples": int(native_schedule.sample_states.shape[0]),
            "native_vlm_schedule_controls": list(native_schedule.control_names),
            "segment_target_residuals": target_residuals,
            "allocated_segment_commands_rad": segment_commands,
        }, indent=2, sort_keys=True, allow_nan=False))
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
        measured_commands = {
            tag: {
                name: float(scheduled_probe.metrics[f"{tag}_{name}_deflection_rad"])
                for name in commands
            }
            for tag, commands in segment_commands.items()
        }
        for tag, commands in segment_commands.items():
            for name, command in commands.items():
                if not np.isclose(
                    measured_commands[tag][name], command, rtol=0.0, atol=1.0e-8
                ):
                    raise AssertionError(
                        f"{tag} {name} command was not applied by the RCAIDE segment configuration."
                    )
        reports["BWB_segment_scheduled_controls"] = {
            "mission_converged": scheduled_probe.converged,
            "schedule_sample_count": int(native_schedule.sample_states.shape[0]),
            "schedule_control_names": list(native_schedule.control_names),
            "target_residuals": target_residuals,
            "commands_by_segment_rad": {
                tag: {name: float(value) for name, value in commands.items()}
                for tag, commands in segment_commands.items()
            },
            "measured_commands_by_segment_rad": measured_commands,
            "pitch_moment_trim_enabled": False,
            "inner_pitch_trim_tested_separately": args.pitch_moment_trim,
            "metrics": dict(scheduled_probe.metrics),
        }

    serialized = json.dumps(reports, indent=2, sort_keys=True, allow_nan=False)
    print(serialized)
    if args.report_output is not None:
        args.report_output.parent.mkdir(parents=True, exist_ok=True)
        args.report_output.write_text(serialized + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    main()
