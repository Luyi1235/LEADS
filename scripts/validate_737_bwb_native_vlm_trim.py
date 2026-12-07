"""Validate implicit longitudinal trim and its cross-layout gradient on native RCAIDE VLM."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np


def _cg(vehicle):
    return np.asarray(
        vehicle.mass_properties.center_of_gravity, dtype=float
    ).reshape(-1, 3)[0]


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
    from cross_layout_morphing.adapters import (
        make_activation_aware_native_rcaide_vlm_objective,
        make_alpha_conditions_provider,
    )
    from cross_layout_morphing.optimization import MorphOptimizationProblem
    from cross_layout_morphing.reference_cases import (
        build_737_bwb_whole_vehicle_transition,
        build_737_bwb_elevator_morph_basis,
        whole_vehicle_vlm_patch_order,
    )
    from cross_layout_morphing.trim import NativeVLMTrimProblem, solve_trim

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
        # The combined elevator/flap/aileron mode retains more BWB
        # pitch authority than any isolated control surface. Keep the
        # operational bounds strict and report infeasibility rather than
        # widening them to force a root.
        target_control_surface_tags=("elevator", "flap", "aileron"),
        target_elevon_tags=("flap", "aileron"),
        target_control_sign=-1.0,
        perturbation_degrees=1.0,
        n_spanwise_panels=n_spanwise,
        n_chordwise_panels=n_chordwise,
    )
    patch_order = whole_vehicle_vlm_patch_order()
    if set(control_basis.patch_ids) != set(patch_order):
        raise AssertionError("Elevator/elevon basis does not cover the canonical whole-vehicle patch set.")

    conditions = _conditions(Data)
    settings = _settings(Data)
    conditions_provider = make_alpha_conditions_provider(
        Data, conditions, design_index=-1
    )
    ref_a, ref_b = _reference(vehicle_737), _reference(vehicle_bwb)
    cg_a, cg_b = _cg(vehicle_737), _cg(vehicle_bwb)

    def activation_provider(design, xp):
        return transition.evaluate(xp.asarray(design)[0], xp=xp).activation_weights

    def reference_provider(design, xp, distribution):
        alpha = xp.asarray(design)[0]
        return tuple(a + alpha * (b - a) for a, b in zip(ref_a, ref_b))

    native_objective = make_activation_aware_native_rcaide_vlm_objective(
        patch_activation_provider=activation_provider,
        patch_ids=patch_order,
        center_of_gravity_a=cg_a,
        center_of_gravity_b=cg_b,
        conditions=conditions,
        conditions_provider=conditions_provider,
        settings=settings,
        scalarizer=lambda result, design: result.CDrag_induced[0, 0],
        aircraft_geometry=transition.source,
        reference_geometry_provider=reference_provider,
        Data=Data,
        vlm_solver=VLM,
    )
    morph_problem = MorphOptimizationProblem(
        transition.source,
        transition.target,
        aerodynamic_objective=lambda lattice, design: jnp.asarray(0.0),
        patch_order=patch_order,
        shape_mode_provider=control_basis,
        n_shape_modes=1,
        coefficient_bounds=(-np.deg2rad(10.0), np.deg2rad(10.0)),
        shape_regularization_weight=0.0,
        initial_alpha=0.5,
        enforce_c0=False,
    )

    mass_a = float(vehicle_737.mass_properties.takeoff)
    mass_b = float(vehicle_bwb.mass_properties.takeoff)

    def weight_provider(layout_fraction, xp):
        return (
            (1.0 - layout_fraction) * mass_a
            + layout_fraction * mass_b
        ) * 9.80665

    velocity = float(conditions.freestream.velocity[0, 0])
    dynamic_pressure = 0.5 * 1.225 * velocity**2
    trim_problem = NativeVLMTrimProblem(
        morph_problem,
        native_objective,
        weight_provider=weight_provider,
        dynamic_pressure=dynamic_pressure,
        lift_residual_scale=1.0,
        moment_residual_scale=1.0,
    )

    flight_bounds = (np.deg2rad(-2.0), np.deg2rad(14.0))
    control_bounds = (-np.deg2rad(25.0), np.deg2rad(25.0))
    lower = jnp.asarray([flight_bounds[0], control_bounds[0]])
    upper = jnp.asarray([flight_bounds[1], control_bounds[1]])
    midpoint = 0.5 * (lower + upper)
    half_range = 0.5 * (upper - lower)

    def bounded_controls(raw):
        return midpoint + half_range * jnp.tanh(raw)

    def bounded_residual(raw_controls, layout_fraction):
        return trim_problem.residual(
            bounded_controls(raw_controls), layout_fraction
        )

    initial_raw = jnp.zeros((2,))

    def trim_at(layout_fraction):
        root_result = solve_trim(
            bounded_residual,
            initial_raw,
            jnp.asarray(layout_fraction),
            max_iterations=45,
            tolerance=2.e-8,
            damping=1.e-8,
            maximum_step_norm=0.5,
        )
        physical_controls = bounded_controls(root_result.controls)
        evaluation = trim_problem.evaluate(
            physical_controls, jnp.asarray(layout_fraction), xp=jnp
        )
        if not bool(np.asarray(root_result.converged)):
            initial_controls = bounded_controls(initial_raw)
            initial_residual = trim_problem.residual(
                initial_controls, jnp.asarray(layout_fraction)
            )
            initial_jacobian = jax.jacfwd(
                lambda values: trim_problem.residual(
                    values, jnp.asarray(layout_fraction)
                )
            )(initial_controls)
            raise AssertionError(
                f"Trim failed at layout fraction {layout_fraction}: "
                f"raw_controls={np.asarray(root_result.controls)}, "
                f"physical_controls={np.asarray(physical_controls)}, "
                f"residual={np.asarray(root_result.residual)}, "
                f"initial_residual={np.asarray(initial_residual)}, "
                f"initial_jacobian={np.asarray(initial_jacobian)}, "
                f"control_authority_by_layout={control_authority}"
            )
        return root_result, physical_controls, evaluation

    control_authority = {}
    for fraction in (0.0, 0.5, 1.0):
        initial_controls = bounded_controls(initial_raw)
        initial_residual = trim_problem.residual(
            initial_controls, jnp.asarray(fraction)
        )
        initial_jacobian = jax.jacfwd(
            lambda values: trim_problem.residual(values, jnp.asarray(fraction))
        )(initial_controls)
        initial_residual_host = np.asarray(initial_residual, dtype=float)
        initial_jacobian_host = np.asarray(initial_jacobian, dtype=float)
        linearized_step = np.linalg.lstsq(
            initial_jacobian_host, -initial_residual_host, rcond=None
        )[0]
        linearized_controls = np.asarray(initial_controls, dtype=float) + linearized_step
        linearized_within_bounds = bool(
            np.all(linearized_controls >= np.asarray(lower))
            and np.all(linearized_controls <= np.asarray(upper))
        )
        control_authority[str(fraction)] = {
            "initial_residual": initial_residual_host.tolist(),
            "trim_jacobian": initial_jacobian_host.tolist(),
            "dCM_d_control_per_radian": float(initial_jacobian_host[1, 1]),
            "linearized_newton_step_degrees": np.rad2deg(linearized_step).tolist(),
            "linearized_controls_degrees": np.rad2deg(linearized_controls).tolist(),
            "linearized_controls_within_bounds": linearized_within_bounds,
        }

    # Diagnose each BWB pitch-capable surface independently. The current
    # combined mode ties all surfaces to one deflection; this report measures
    # whether that allocation is hiding useful control authority.
    individual_bwb_control_authority = {}
    for target_tag in ("elevator", "flap", "aileron"):
        target_elevons = (target_tag,) if target_tag in ("flap", "aileron") else ()
        individual_basis = build_737_bwb_elevator_morph_basis(
            vehicle_737, vehicle_bwb, transition,
            source_wing_tag="horizontal_stabilizer",
            target_wing_tag="main_wing",
            control_surface_tag="elevator",
            target_control_surface_tags=(target_tag,),
            target_elevon_tags=target_elevons,
            target_control_sign=-1.0,
            perturbation_degrees=1.0,
            n_spanwise_panels=n_spanwise,
            n_chordwise_panels=n_chordwise,
        )
        individual_morph = MorphOptimizationProblem(
            transition.source,
            transition.target,
            aerodynamic_objective=lambda lattice, design: jnp.asarray(0.0),
            patch_order=patch_order,
            shape_mode_provider=individual_basis,
            n_shape_modes=1,
            coefficient_bounds=(-np.deg2rad(25.0), np.deg2rad(25.0)),
            shape_regularization_weight=0.0,
            initial_alpha=1.0,
            enforce_c0=False,
        )
        individual_trim = NativeVLMTrimProblem(
            individual_morph,
            native_objective,
            weight_provider=weight_provider,
            dynamic_pressure=dynamic_pressure,
            lift_residual_scale=1.0,
            moment_residual_scale=1.0,
        )
        nominal_controls = jnp.asarray([np.deg2rad(3.0), 0.0])
        nominal_residual = individual_trim.residual(
            nominal_controls, jnp.asarray(1.0)
        )
        nominal_jacobian = jax.jacfwd(
            lambda values: individual_trim.residual(values, jnp.asarray(1.0))
        )(nominal_controls)
        individual_bwb_control_authority[target_tag] = {
            "initial_residual": np.asarray(nominal_residual, dtype=float).tolist(),
            "dCL_d_flight_alpha_per_radian": float(np.asarray(nominal_jacobian[0, 0])),
            "dCL_d_surface_per_radian": float(np.asarray(nominal_jacobian[0, 1])),
            "dCM_d_flight_alpha_per_radian": float(np.asarray(nominal_jacobian[1, 0])),
            "dCM_d_surface_per_radian": float(np.asarray(nominal_jacobian[1, 1])),
            "linearized_control_only_deflection_degrees": float(np.rad2deg(
                -nominal_residual[1] / nominal_jacobian[1, 1]
            )),
        }

    endpoint_reports = {}
    for fraction in (0.0, 1.0, 0.5):
        root_result, controls, evaluation = trim_at(fraction)
        endpoint_reports[str(fraction)] = {
            "flight_alpha_degrees": float(np.rad2deg(np.asarray(controls[0]))),
            "elevator_or_elevon_degrees": float(np.rad2deg(np.asarray(controls[1]))),
            "CLift": float(np.asarray(evaluation.lift_coefficient)),
            "CL_target": float(np.asarray(evaluation.target_lift_coefficient)),
            "CM": float(np.asarray(evaluation.pitching_moment_coefficient)),
            "CDi": float(np.asarray(evaluation.induced_drag_coefficient)),
            "residual_norm": float(np.asarray(root_result.residual_norm)),
            "converged": bool(np.asarray(root_result.converged)),
        }

    def trimmed_drag(layout_fraction):
        root_result = solve_trim(
            bounded_residual,
            initial_raw,
            layout_fraction,
            max_iterations=45,
            tolerance=2.e-8,
            damping=1.e-8,
            maximum_step_norm=0.5,
        )
        controls = bounded_controls(root_result.controls)
        return trim_problem.evaluate(
            controls, layout_fraction, xp=jnp
        ).induced_drag_coefficient

    layout = jnp.asarray(0.47)
    automatic = jax.grad(trimmed_drag)(layout)
    step = 1.e-3
    finite = (
        trimmed_drag(layout + step) - trimmed_drag(layout - step)
    ) / (2.0 * step)
    gradient_error = float(np.abs(np.asarray(automatic - finite)))
    np.testing.assert_allclose(
        np.asarray(automatic), np.asarray(finite),
        rtol=3.e-2, atol=2.e-4,
    )

    print(json.dumps({
        "solver": "pinned RCAIDE native VLM with activation-aware topology and implicit trim",
        "trim_unknowns": ["flight_angle_of_attack_rad", "elevator_or_elevon_rad"],
        "trim_residuals": ["CLift - weight/(q*S_ref)", "CM_about_interpolated_CG"],
        "control_authority_by_layout": control_authority,
        "individual_bwb_control_authority": individual_bwb_control_authority,
        "layout_endpoint_and_midpoint_trim": endpoint_reports,
        "gradient_layout_fraction": float(layout),
        "jax_trimmed_CDi_gradient": float(np.asarray(automatic)),
        "finite_difference_trimmed_CDi_gradient": float(np.asarray(finite)),
        "gradient_absolute_error": gradient_error,
        "passed": True,
    }, indent=2))


if __name__ == "__main__":
    main()
