#!/usr/bin/env python
"""Joint range optimization of a native RCAIDE layout mission.

The design vector spans planform geometry, payload/weight, payload loading
station (which drives RCAIDE component CG), elevator command and mission
conditions. The objective is maximum mission range;
RCAIDE force equilibrium is solved inside each mission, while lift residual,
pitching moment, static margin, elevator travel, MTOW, payload and fuel reserve
are imposed as simultaneous constraints.

The CG variable is a payload loading-station shift. Cabin and cargo-bay
component locations are updated before RCAIDE rebuilds the passenger layout
and recomputes component CG; fuel CG continues to follow the tank model.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "RCAIDE_LEADS"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(UPSTREAM))

from cross_layout_morphing.joint_optimization import (
    DesignVariable,
    JointDesignProblem,
    OutputConstraint,
)
from cross_layout_morphing.mission import RCAIDEMissionEvaluator
from cross_layout_morphing.adapters import (
    MorphedControlSurfaceMode,
    install_morphed_vlm_on_mission,
)
from cross_layout_morphing.reference_cases.control_surface_transition import (
    build_737_bwb_elevator_morph_basis,
)
from cross_layout_morphing.reference_cases.whole_vehicle_transition import (
    build_737_bwb_whole_vehicle_transition,
    whole_vehicle_vlm_patch_order,
)
from cross_layout_morphing.rcaide_mission import (
    build_standard_climb_cruise_descent_mission,
    build_vehicle_analyses,
    sequential_mission_converged,
    extract_sequential_mission_metrics,
    configure_symmetric_elevons,
    set_control_surface_deflections,
    shift_payload_loading_stations,
)
from cross_layout_morphing.reference_cases.mission_transition import (
    build_planform_transition_vehicle,
)


def _factories():
    module_737 = importlib.import_module("VnV.Vehicles.Boeing_737")
    module_bwb = importlib.import_module("VnV.Vehicles.BWB")

    def make_737():
        return module_737.vehicle_setup()

    def make_bwb():
        return module_bwb.vehicle_setup()

    def make_transition(fraction: float = 0.5):
        return build_planform_transition_vehicle(
            make_737(), make_bwb(), fraction=fraction
        )

    factories = {
        "737": (make_737, "transport"),
        "transition": (make_transition, "transport"),
        "bwb": (make_bwb, "bwb"),
    }
    return factories, (make_737, make_bwb)


def _design_variables(layout_name: str, *, pitch_moment_trim: bool = False):
    variables = [
        DesignVariable("wing_span_scale", "geometry", 1.0, 0.95, 1.05, 1.0),
        DesignVariable("wing_root_chord_scale", "geometry", 1.0, 0.95, 1.05, 1.0),
        DesignVariable("wing_sweep_delta_deg", "geometry", 0.0, -2.0, 2.0, 2.0),
        DesignVariable("wing_twist_delta_deg", "geometry", 0.0, -1.0, 1.0, 1.0),
        DesignVariable("payload_mass_kg", "weight", 16000.0, 15500.0, 18000.0, 16000.0),
        DesignVariable("payload_station_shift_m", "cg", 0.0, -1.0, 1.0, 1.0),
        DesignVariable("cruise_altitude_m", "mission", 10668.0, 9000.0, 12000.0, 10000.0),
        DesignVariable("cruise_air_speed_m_s", "mission", 230.412, 205.0, 250.0, 230.0),
        DesignVariable("cruise_distance_m", "mission", 1852000.0, 926000.0, 4000000.0, 1852000.0),
    ]
    if not pitch_moment_trim:
        variables.insert(
            6,
            DesignVariable("elevator_deflection_rad", "control", 0.0, -0.436332, 0.436332, 0.436332),
        )
    if layout_name == "bwb":
        variables.append(
            DesignVariable("flap_deflection_rad", "control", 0.0, -0.436332, 0.436332, 0.436332)
        )
        if not pitch_moment_trim:
            variables.append(
                DesignVariable("aileron_deflection_rad", "control", 0.0, -0.436332, 0.436332, 0.436332)
            )
    if layout_name == "transition":
        variables.insert(
            0,
            DesignVariable("layout_fraction", "geometry", 0.5, 0.10, 0.90, 0.5),
        )
    if layout_name != "bwb":
        variables.insert(
            4 if layout_name == "737" else 5,
            DesignVariable("horizontal_tail_scale", "geometry", 1.0, 0.90, 1.10, 1.0),
        )
    return variables

def _make_problem(layout_name: str, vehicle_factory, weight_model: str, *,
                  endpoint_factories,
                  max_mission_cm: float = 0.01,
                  pitch_moment_trim: bool = False):

    def apply_planform_design(vehicle, design):
        from RCAIDE.Library.Methods.Geometry.Planform.wing_planform import wing_planform

        wing = vehicle.wings["main_wing"]
        reference_area_ratio = float(vehicle.reference_area) / float(wing.areas.reference)
        wing.spans.projected = float(wing.spans.projected) * design["wing_span_scale"]
        wing.chords.root = float(wing.chords.root) * design["wing_root_chord_scale"]
        sweep_delta = np.deg2rad(design["wing_sweep_delta_deg"])
        twist_delta = np.deg2rad(design["wing_twist_delta_deg"])
        wing.sweeps.quarter_chord = float(wing.sweeps.quarter_chord) + sweep_delta
        for section in wing.segments:
            if section.sweeps.quarter_chord is not None:
                section.sweeps.quarter_chord = float(section.sweeps.quarter_chord) + sweep_delta
            section.twist = float(section.twist) + twist_delta

        if "horizontal_tail_scale" in design and "horizontal_stabilizer" in vehicle.wings:
            tail = vehicle.wings["horizontal_stabilizer"]
            tail_scale = np.sqrt(design["horizontal_tail_scale"])
            tail.spans.projected = float(tail.spans.projected) * tail_scale
            tail.chords.root = float(tail.chords.root) * tail_scale

        for candidate_wing in vehicle.wings:
            wing_planform(candidate_wing)
        vehicle.reference_area = reference_area_ratio * float(wing.areas.reference)
        vehicle.reference_span = float(wing.spans.projected)
        vehicle.reference_chord = float(wing.chords.mean_aerodynamic)
        return vehicle

    def build_morph_pair_and_control_modes(design):
        source_factory, target_factory = endpoint_factories
        source_vehicle = apply_planform_design(source_factory(), design)
        target_vehicle = apply_planform_design(target_factory(), design)

        # Canonical endpoint lattices are the zero-command reference.
        # Mission commands are applied through the displacement bases inside
        # every native VLM call, including RCAIDE's control finite differences.
        for endpoint_vehicle in (source_vehicle, target_vehicle):
            for endpoint_wing in endpoint_vehicle.wings:
                for control in endpoint_wing.control_surfaces:
                    control.deflection = 0.0
                    if hasattr(control, "secondary_deflection"):
                        control.secondary_deflection = 0.0

        transition = build_737_bwb_whole_vehicle_transition(
            source_vehicle, target_vehicle,
            n_spanwise_panels=12, n_chordwise_panels=4,
        )
        common = dict(n_spanwise_panels=12, n_chordwise_panels=4)
        elevator_basis = build_737_bwb_elevator_morph_basis(
            source_vehicle, target_vehicle, transition, **common
        )
        flap_basis = build_737_bwb_elevator_morph_basis(
            source_vehicle, target_vehicle, transition,
            source_wing_tag="main_wing",
            target_wing_tag="main_wing",
            control_surface_tag="flap",
            target_control_surface_tags=("flap",),
            **common,
        )
        aileron_basis = build_737_bwb_elevator_morph_basis(
            source_vehicle, target_vehicle, transition,
            source_wing_tag="main_wing",
            target_wing_tag="main_wing",
            control_surface_tag="aileron",
            target_control_surface_tags=("aileron",),
            target_elevon_tags=("aileron",),
            **common,
        )
        modes = {
            "elevator": MorphedControlSurfaceMode(
                "elevator", elevator_basis,
                "horizontal_stabilizer", "elevator",
                "main_wing", "elevator",
            ),
            "flap": MorphedControlSurfaceMode(
                "flap", flap_basis,
                "main_wing", "flap", "main_wing", "flap",
            ),
            "aileron": MorphedControlSurfaceMode(
                "aileron", aileron_basis,
                "main_wing", "aileron", "main_wing", "aileron",
                source_condition_name="aileron",
                target_condition_name="elevon",
            ),
        }
        return transition, modes
    if not np.isfinite(max_mission_cm) or max_mission_cm <= 0.0:
        raise ValueError("max_mission_cm must be finite and positive.")
    if not isinstance(pitch_moment_trim, bool):
        raise TypeError("pitch_moment_trim must be boolean.")
    variables = _design_variables(layout_name, pitch_moment_trim=pitch_moment_trim)
    names = [item.name for item in variables]
    index = {name: i for i, name in enumerate(names)}
    control_surface_tags = (
        ("elevator", "flap", "aileron")
        if layout_name == "bwb"
        else ("elevator",)
    )

    def unpack(vector):
        return {name: float(vector[i]) for name, i in index.items()}

    def vehicle_builder(vector):
        design = unpack(vector)
        vehicle = (
            vehicle_factory(design["layout_fraction"])
            if layout_name == "transition"
            else vehicle_factory()
        )
        apply_planform_design(vehicle, design)

        vehicle.mass_properties.payload = design["payload_mass_kg"]
        max_fuel = float(getattr(vehicle.mass_properties, "max_fuel", 0.0) or 0.0)
        if np.isfinite(max_fuel) and max_fuel > 0.0:
            # Start with a realistic dispatch load; zero fuel made every
            # fuel-reserve constraint fail before the mission even started.
            vehicle.mass_properties.fuel = 0.85 * max_fuel
        shift_payload_loading_stations(vehicle, design["payload_station_shift_m"])
        control_commands = {
            "elevator": design.get("elevator_deflection_rad", 0.0),
        }
        if layout_name == "bwb":
            # Flap is already symmetric. Convert ONLY the outboard aileron:
            # two Elevons would overwrite the same native VLM channel.
            configure_symmetric_elevons(
                vehicle,
                wing_tag="main_wing",
                surface_tags=("aileron",),
            )
            control_commands["flap"] = design["flap_deflection_rad"]
            if "aileron_deflection_rad" in design:
                control_commands["aileron"] = design["aileron_deflection_rad"]
        set_control_surface_deflections(vehicle, control_commands)
        return vehicle

    def analyses_builder(vehicle, vector):
        design = unpack(vector)
        temperature = max(216.65, 288.15 - 0.0065 * design["cruise_altitude_m"])
        speed_of_sound = np.sqrt(1.4 * 287.05287 * temperature)
        mach = design["cruise_air_speed_m_s"] / speed_of_sound
        return build_vehicle_analyses(
            vehicle,
            layout=weight_model,
            mach=float(mach),
            spanwise_panels=12,
            chordwise_panels=4,
            compute_center_of_gravity=True,
            update_max_fuel_capacity=(layout_name != "transition"),
            compute_moments_of_inertia=pitch_moment_trim,
        )

    def mission_builder(vehicle, analyses, vector):
        design = unpack(vector)
        return build_standard_climb_cruise_descent_mission(
            vehicle,
            analyses,
            altitude=design["cruise_altitude_m"],
            air_speed=design["cruise_air_speed_m_s"],
            cruise_distance=design["cruise_distance_m"],
            solver_tolerance=1.0e-6,
            number_of_control_points=5,
            mission_tag=f"{layout_name}_joint_design_mission",
            pitch_moment_trim=pitch_moment_trim,
            elevator_trim_guess_degrees=float(np.rad2deg(
                design.get("elevator_deflection_rad", 0.0)
            )),
        )

    def metrics_extractor(mission_result, vehicle, vector):
        metrics = extract_sequential_mission_metrics(
            mission_result,
            vehicle,
            vector,
            control_surface_tags=control_surface_tags,
            control_condition_names={"aileron": "elevon"} if layout_name == "bwb" else None,
            expected_control_commands={
                tag: unpack(vector)[f"{tag}_deflection_rad"]
                for tag in control_surface_tags
                if f"{tag}_deflection_rad" in unpack(vector)
            },
        )
        installation = installation_state.get("installation")
        if installation is None:
            raise RuntimeError("Morphed VLM installation was not attached before Mission evaluation.")
        if installation.aerodynamic_vlm_calls < 1 or installation.stability_vlm_calls < 1:
            raise RuntimeError("Mission did not execute both morphed aerodynamic and stability VLM paths.")
        metrics["morphed_aerodynamic_vlm_calls"] = float(installation.aerodynamic_vlm_calls)
        metrics["morphed_stability_vlm_calls"] = float(installation.stability_vlm_calls)
        metrics["morphed_layout_fraction"] = float(installation.morph_fraction)
        primary_history = [
            item for item in installation.control_command_history
            if float(item.get("__primary_conditions__", 0.0)) > 0.5
        ]
        metrics["morphed_primary_condition_command_samples"] = float(len(primary_history))
        metrics["morphed_mission_elevator_command_abs_max"] = float(
            max((abs(float(item.get("elevator", 0.0))) for item in primary_history), default=0.0)
        )
        return metrics

    def failure_metrics(mission_result, vehicle, vector):
        cg = float(np.asarray(vehicle.mass_properties.center_of_gravity).reshape(-1, 3)[0, 0])
        metrics = {
            "fuel_burn": 1.0e6,
            "takeoff_mass": float(vehicle.mass_properties.max_takeoff) + 1.0e6,
            "landing_mass": 1.0e6,
            "cg_x_initial": cg,
            "cg_x_final": cg,
            "cg_x_mean": cg,
            "cg_x_drift": 0.0,
            "cg_x_drift_abs": 0.0,
            "neutral_point_x": 0.0,
            "static_margin_min": -1.0,
            "pitch_moment_coefficient": 1.0,
            "pitch_moment_coefficient_abs_max": 1.0,
            "pitch_moment_coefficient_mission_abs_max": 1.0,
            "lift_trim_residual": 1.0,
            "axial_force_residual": 1.0,
            "mission_force_residual_max": 1.0,
            "mission_pitch_moment_residual_max": 1.0,
            "elevator_deflection_rad": 1.0,
            "elevator_deflection_max": 1.0,
            "range": 0.0,
            "payload_mass": float(vehicle.mass_properties.max_payload) + 1.0e6,
            "max_payload_mass": float(vehicle.mass_properties.max_payload),
            "max_takeoff_mass": float(vehicle.mass_properties.max_takeoff),
            "mtow_margin": -1.0e6,
            "payload_margin": -1.0e6,
            "fuel_margin": -1.0,
            "pitch_control_deflection_max": 1.0,
            "pitch_control_deflection_rms": 1.0,
        }
        for surface_tag in control_surface_tags:
            metrics[f"{surface_tag}_deflection_rad"] = 1.0
            metrics[f"{surface_tag}_deflection_max"] = 1.0

        # Failed Missions still carry useful residual histories. Preserve them
        # in the report instead of replacing every diagnostic with sentinels.
        try:
            partial = extract_sequential_mission_metrics(
                mission_result,
                vehicle,
                vector,
                control_surface_tags=control_surface_tags,
                control_condition_names={"aileron": "elevon"} if layout_name == "bwb" else None,
            )
            metrics.update(partial)
            metrics["mission_metric_extraction_failed"] = 0.0
        except Exception:
            metrics["mission_metric_extraction_failed"] = 1.0

        installation = installation_state.get("installation")
        if installation is not None:
            metrics["morphed_aerodynamic_vlm_calls"] = float(
                installation.aerodynamic_vlm_calls
            )
            metrics["morphed_stability_vlm_calls"] = float(
                installation.stability_vlm_calls
            )
            history = installation.control_command_history
            metrics["morphed_control_command_samples"] = float(len(history))
            primary_history = [
                item for item in history
                if float(item.get("__primary_conditions__", 0.0)) > 0.5
            ]
            metrics["morphed_primary_condition_command_samples"] = float(len(primary_history))
            for mode_name in ("elevator", "flap", "aileron"):
                metrics[f"morphed_{mode_name}_command_abs_max"] = float(
                    max((abs(float(item.get(mode_name, 0.0))) for item in history), default=0.0)
                )
                metrics[f"morphed_mission_{mode_name}_command_abs_max"] = float(
                    max((abs(float(item.get(mode_name, 0.0))) for item in primary_history), default=0.0)
                )
        return metrics

    installation_state = {}

    def mission_initializer(mission, vehicle, vector):
        design = unpack(vector)
        morph_transition, control_modes = build_morph_pair_and_control_modes(design)
        morph_fraction = design.get(
            "layout_fraction",
            0.0 if layout_name == "737" else 1.0 if layout_name == "bwb" else 0.5,
        )
        installation_state["installation"] = install_morphed_vlm_on_mission(
            mission,
            morph_transition,
            morph_fraction,
            patch_order=whole_vehicle_vlm_patch_order(),
            patch_stability=True,
            control_surface_modes=control_modes,
        )

    evaluator = RCAIDEMissionEvaluator(
        vehicle_builder=vehicle_builder,
        analyses_builder=analyses_builder,
        mission_builder=mission_builder,
        metrics_extractor=metrics_extractor,
        mission_initializer=mission_initializer,
        convergence_checker=lambda result: sequential_mission_converged(
            result,
            residual_tolerance=1.0e-5,
            require_pitch_moment_trim=pitch_moment_trim,
            moment_residual_tolerance=1.0e-5,
        ),
        failure_metrics=failure_metrics,
    )

    # Read the layout-specific structural limits from an unmodified reference.
    reference_vehicle = (
        vehicle_factory(0.5) if layout_name == "transition" else vehicle_factory()
    )
    mtow = float(reference_vehicle.mass_properties.max_takeoff)
    max_payload = float(reference_vehicle.mass_properties.max_payload)

    constraints = []
    if pitch_moment_trim:
        # The native Mission already closes total moment_y at every point.
        # Constrain its actual equation residual, not aerodynamic CM alone.
        constraints.append(
            OutputConstraint("mission_pitch_moment_residual_max", "<", 1.0e-5, 1.0e-5)
        )
    else:
        constraints.extend([
            OutputConstraint("pitch_moment_coefficient", "=", 0.0, 0.05),
            # Signed cruise means can cancel. Reject excessive moments at ANY
            # sampled point across climb, cruise and descent.
            OutputConstraint("pitch_moment_coefficient_mission_abs_max", "<",
                             max_mission_cm, max_mission_cm),
        ])
    constraints.extend([
        OutputConstraint("static_margin_min", ">", 0.05, 0.05),
        OutputConstraint("cg_x_drift_abs", "<", 0.50, 0.50),
        OutputConstraint("pitch_control_deflection_max", "<", np.deg2rad(25.0), np.deg2rad(25.0)),
        OutputConstraint("mtow_margin", ">", 0.0, mtow),
        OutputConstraint("payload_margin", ">", 0.0, max_payload),
        OutputConstraint("fuel_margin", ">", 0.15, 0.15),
    ])
    for surface_tag in control_surface_tags:
        constraints.append(
            OutputConstraint(
                f"{surface_tag}_deflection_max",
                "<",
                np.deg2rad(25.0),
                np.deg2rad(25.0),
            )
        )
    return JointDesignProblem(
        evaluator,
        variables,
        objective="range",
        objective_scale=1.0e6,
        objective_sense="maximize",
        constraints=constraints,
        require_mission_convergence=True,
        mission_failure_penalty=1.0e3,
        cache_size=512,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--layout", choices=("737", "transition", "bwb", "all"), default="737"
    )
    parser.add_argument("--max-iterations", type=int, default=8)
    parser.add_argument("--tolerance", type=float, default=1.0e-4)
    parser.add_argument("--max-mission-cm", type=float, default=0.01,
                        help="Screening bound on absolute aerodynamic CM at every mission point.")
    parser.add_argument(
        "--pitch-moment-trim",
        action="store_true",
        help="Solve moment_y=0 inside every RCAIDE mission segment with a bounded elevator.",
    )
    parser.add_argument("--finite-difference-step", type=float, default=1.0e-3,
                        help="Absolute finite-difference step in scaled design coordinates.")
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Run one converged initial-design Mission evaluation without finite-difference optimization.",
    )
    args = parser.parse_args()

    factories, endpoint_factories = _factories()
    selected = tuple(factories) if args.layout == "all" else (args.layout,)
    reports = {}
    for layout in selected:
        factory, weight_model = factories[layout]
        problem = _make_problem(
            layout,
            factory,
            weight_model,
            endpoint_factories=endpoint_factories,
            max_mission_cm=args.max_mission_cm,
            pitch_moment_trim=args.pitch_moment_trim,
        )
        if args.evaluate_only:
            evaluation = problem.evaluate(problem.initial_design)
            reports[layout] = {
                "optimization_mode": "initial-design mission evaluation only",
                "pitch_moment_trim_enabled": args.pitch_moment_trim,
                "mission_converged": evaluation.mission_converged,
                "feasible": problem.is_feasible(evaluation),
                "design": dict(evaluation.design),
                "objective_range_m": float(evaluation.outputs["range"]),
                "outputs": dict(evaluation.outputs),
                "constraint_residuals": dict(problem.constraint_residuals(evaluation)),
                "mission_evaluations": 1,
                "max_mission_cm_limit": args.max_mission_cm,
            }
        else:
            solution = problem.optimize(
                max_iterations=args.max_iterations,
                tolerance=args.tolerance,
                finite_difference_step=args.finite_difference_step,
                display=True,
            )
            reports[layout] = {
                "optimization_mode": "SLSQP joint optimization",
                "pitch_moment_trim_enabled": args.pitch_moment_trim,
                "success": solution.success,
                "message": solution.message,
                "iterations": solution.iterations,
                "design": dict(solution.design),
                "objective_range_m": solution.objective,
                "outputs": dict(solution.outputs),
                "constraint_residuals": dict(solution.constraint_residuals),
                "mission_evaluations": len(solution.history),
                "max_mission_cm_limit": args.max_mission_cm,
                "finite_difference_step_scaled": args.finite_difference_step,
            }

    print(json.dumps(reports, indent=2, sort_keys=True, allow_nan=False))
    if args.evaluate_only:
        if any(report["mission_converged"] is not True for report in reports.values()):
            raise SystemExit("One or more initial-design native RCAIDE missions did not converge.")
    elif any(not report["success"] for report in reports.values()):
        raise SystemExit("One or more layout joint optimizations did not converge feasibly.")


if __name__ == "__main__":
    main()
