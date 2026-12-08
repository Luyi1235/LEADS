"""Diagnose and validate a stability-referenced 737-to-BWB trim case.

The upstream BWB VnV vehicle declares a CG at x=27 m. This script first
measures the local neutral point with the native VLM, then builds a separate
diagnostic reference case with a declared 5% MAC static margin. The upstream
vehicle object and its source CG are never modified. Passing this script
validates the trim/morph chain for the calibrated reference case; it does not
certify the source BWB mass distribution.
"""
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
    return (
        float(vehicle.reference_area),
        float(wing.spans.projected),
        float(wing.chords.mean_aerodynamic),
    )


def _conditions(Data):
    conditions = Data()
    conditions.aerodynamics = Data()
    conditions.aerodynamics.angles = Data()
    conditions.aerodynamics.angles.alpha = np.array([[np.deg2rad(6.0)]])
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
    from cross_layout_morphing.control_allocation import allocate_control_authority
    from cross_layout_morphing.optimization import MorphOptimizationProblem
    from cross_layout_morphing.reference_cases import (
        build_737_bwb_whole_vehicle_transition,
        build_737_bwb_elevator_morph_basis,
        whole_vehicle_vlm_patch_order,
    )
    from cross_layout_morphing.trim import (
        NativeVLMTrimProblem,
        center_of_gravity_x_for_static_margin,
        estimate_neutral_point_x,
        solve_trim,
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
    patch_order = whole_vehicle_vlm_patch_order()
    conditions = _conditions(Data)
    settings = _settings(Data)
    conditions_provider = make_alpha_conditions_provider(
        Data, conditions, design_index=-1
    )
    ref_a, ref_b = _reference(vehicle_737), _reference(vehicle_bwb)
    cg_a, cg_b_source = _cg(vehicle_737), _cg(vehicle_bwb)
    mass_a = float(vehicle_737.mass_properties.takeoff)
    mass_b = float(vehicle_bwb.mass_properties.takeoff)
    velocity = float(conditions.freestream.velocity[0, 0])
    dynamic_pressure = 0.5 * 1.225 * velocity**2

    def activation_provider(design, xp):
        return transition.evaluate(xp.asarray(design)[0], xp=xp).activation_weights

    def reference_provider(design, xp, distribution):
        fraction = xp.asarray(design)[0]
        return tuple(a + fraction * (b - a) for a, b in zip(ref_a, ref_b))

    def make_morph_problem(basis):
        if set(basis.patch_ids) != set(patch_order):
            raise AssertionError(
                "Control basis does not cover the canonical whole-vehicle patch set."
            )
        return MorphOptimizationProblem(
            transition.source,
            transition.target,
            aerodynamic_objective=lambda lattice, design: jnp.asarray(0.0),
            patch_order=patch_order,
            shape_mode_provider=basis,
            n_shape_modes=1,
            coefficient_bounds=(-np.deg2rad(25.0), np.deg2rad(25.0)),
            shape_regularization_weight=0.0,
            initial_alpha=0.5,
            enforce_c0=False,
        )

    def make_trim_problem(problem, center_of_gravity_provider=None):
        native_objective = make_activation_aware_native_rcaide_vlm_objective(
            patch_activation_provider=activation_provider,
            patch_ids=patch_order,
            center_of_gravity_a=cg_a,
            center_of_gravity_b=cg_b_source,
            conditions=conditions,
            conditions_provider=conditions_provider,
            settings=settings,
            scalarizer=lambda result, design: result.CDrag_induced[0, 0],
            aircraft_geometry=transition.source,
            reference_geometry_provider=reference_provider,
            center_of_gravity_provider=center_of_gravity_provider,
            Data=Data,
            vlm_solver=VLM,
        )

        def weight_provider(layout_fraction, xp):
            return (
                (1.0 - layout_fraction) * mass_a
                + layout_fraction * mass_b
            ) * 9.80665

        return NativeVLMTrimProblem(
            problem,
            native_objective,
            weight_provider=weight_provider,
            dynamic_pressure=dynamic_pressure,
            lift_residual_scale=1.0,
            moment_residual_scale=1.0,
            flight_alpha_bounds=(np.deg2rad(-2.0), np.deg2rad(14.0)),
        )

    # A probe basis is sufficient for the source neutral-point schedule:
    # at alpha=0, all target-side control choices reduce to the same 737
    # horizontal-tail elevator mode.
    probe_control_basis = build_737_bwb_elevator_morph_basis(
        vehicle_737, vehicle_bwb, transition,
        source_wing_tag="horizontal_stabilizer",
        target_wing_tag="main_wing",
        control_surface_tag="elevator",
        target_control_surface_tags=("elevator",),
        target_control_sign=-1.0,
        perturbation_degrees=1.0,
        n_spanwise_panels=n_spanwise,
        n_chordwise_panels=n_chordwise,
    )
    probe_morph_problem = make_morph_problem(probe_control_basis)
    source_trim_problem = make_trim_problem(probe_morph_problem)
    source_initial_controls = jnp.asarray([np.deg2rad(6.0), 0.0])
    static_margin_fraction = 0.05
    cg_schedule_fractions = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0])
    cg_schedule = []
    stability_schedule = []
    for fraction in cg_schedule_fractions:
        source_jacobian = jax.jacfwd(
            lambda controls: source_trim_problem.residual(
                controls, jnp.asarray(fraction)
            )
        )(source_initial_controls)
        local_reference_chord = (
            (1.0 - fraction) * ref_a[2] + fraction * ref_b[2]
        )
        local_cg = (1.0 - fraction) * cg_a + fraction * cg_b_source
        local_cl_alpha = float(np.asarray(source_jacobian[0, 0]))
        local_cm_alpha = float(np.asarray(source_jacobian[1, 0]))
        local_neutral_point = estimate_neutral_point_x(
            center_of_gravity_x=float(local_cg[0]),
            reference_chord=local_reference_chord,
            lift_curve_slope=local_cl_alpha,
            pitching_moment_slope=local_cm_alpha,
        )
        local_target_cg_x = center_of_gravity_x_for_static_margin(
            local_neutral_point,
            mean_aerodynamic_chord=local_reference_chord,
            static_margin_fraction=static_margin_fraction,
        )
        cg_schedule.append(local_target_cg_x)
        stability_schedule.append({
            "layout_fraction": float(fraction),
            "dCL_dalpha_per_radian": local_cl_alpha,
            "dCM_dalpha_per_radian_about_source_CG": local_cm_alpha,
            "neutral_point_x": local_neutral_point,
            "source_CG_x": float(local_cg[0]),
            "target_CG_x_for_5pct_MAC_margin": local_target_cg_x,
        })

    cg_schedule = np.asarray(cg_schedule, dtype=float)
    cg_b_calibrated = np.array(cg_b_source, copy=True)
    cg_b_calibrated[0] = cg_schedule[-1]
    schedule_fractions_jax = jnp.asarray(cg_schedule_fractions)
    schedule_cg_jax = jnp.asarray(cg_schedule)

    def center_of_gravity_provider(design, xp):
        fraction = xp.asarray(design)[0]
        x_position = xp.interp(
            fraction,
            xp.asarray(schedule_fractions_jax),
            xp.asarray(schedule_cg_jax),
        )
        y_position = (1.0 - fraction) * cg_a[1] + fraction * cg_b_source[1]
        z_position = (1.0 - fraction) * cg_a[2] + fraction * cg_b_source[2]
        return xp.stack((x_position, y_position, z_position))

    # Measure each BWB surface independently about the calibrated CG.
    # The source elevator supplies the sign convention for the transported
    # control command; the target mix is constrained orthogonal to the
    # flight-alpha residual response and maximizes authority in that subspace.
    target_control_tags = ("elevator", "flap", "aileron")
    target_elevon_tags = ("flap", "aileron")
    nominal_controls = jnp.asarray([np.deg2rad(3.0), 0.0])
    source_control_jacobian = jax.jacfwd(
        lambda controls: source_trim_problem.residual(
            controls, jnp.asarray(0.0)
        )
    )(nominal_controls)
    source_control_effectiveness = np.asarray(
        source_control_jacobian[:, 1], dtype=float
    )
    desired_moment_sign = float(np.sign(source_control_effectiveness[1]))
    if desired_moment_sign == 0.0:
        raise AssertionError("The 737 source elevator has no local pitching-moment authority.")

    flight_effectiveness = None
    individual_control_effectiveness = []
    for target_tag in target_control_tags:
        elevon_tags = (target_tag,) if target_tag in target_elevon_tags else ()
        individual_basis = build_737_bwb_elevator_morph_basis(
            vehicle_737, vehicle_bwb, transition,
            source_wing_tag="horizontal_stabilizer",
            target_wing_tag="main_wing",
            control_surface_tag="elevator",
            target_control_surface_tags=(target_tag,),
            target_elevon_tags=elevon_tags,
            target_control_sign=-1.0,
            perturbation_degrees=1.0,
            n_spanwise_panels=n_spanwise,
            n_chordwise_panels=n_chordwise,
        )
        individual_problem = make_morph_problem(individual_basis)
        individual_trim = make_trim_problem(
            individual_problem,
            center_of_gravity_provider=center_of_gravity_provider,
        )
        jacobian = jax.jacfwd(
            lambda controls: individual_trim.residual(
                controls, jnp.asarray(1.0)
            )
        )(nominal_controls)
        jacobian_host = np.asarray(jacobian, dtype=float)
        if flight_effectiveness is None:
            flight_effectiveness = jacobian_host[:, 0]
        else:
            np.testing.assert_allclose(
                jacobian_host[:, 0],
                flight_effectiveness,
                rtol=2.0e-6,
                atol=2.0e-8,
            )
        individual_control_effectiveness.append(jacobian_host[:, 1])

    control_effectiveness_matrix = np.column_stack(
        individual_control_effectiveness
    )
    allocation = allocate_control_authority(
        flight_effectiveness,
        control_effectiveness_matrix,
        desired_moment_sign=desired_moment_sign,
    )

    control_basis = build_737_bwb_elevator_morph_basis(
        vehicle_737, vehicle_bwb, transition,
        source_wing_tag="horizontal_stabilizer",
        target_wing_tag="main_wing",
        control_surface_tag="elevator",
        target_control_surface_tags=target_control_tags,
        target_elevon_tags=target_elevon_tags,
        target_control_sign=-1.0,
        target_control_surface_weights=allocation.weights,
        perturbation_degrees=1.0,
        n_spanwise_panels=n_spanwise,
        n_chordwise_panels=n_chordwise,
    )
    morph_problem = make_morph_problem(control_basis)
    calibrated_trim_problem = make_trim_problem(
        morph_problem,
        center_of_gravity_provider=center_of_gravity_provider,
    )
    realized_control_jacobian = jax.jacfwd(
        lambda controls: calibrated_trim_problem.residual(
            controls, jnp.asarray(1.0)
        )
    )(nominal_controls)
    realized_control_effectiveness = np.asarray(
        realized_control_jacobian[:, 1], dtype=float
    )
    allocated_jacobian = np.column_stack(
        (flight_effectiveness, realized_control_effectiveness)
    )
    allocation_condition_number = float(np.linalg.cond(allocated_jacobian))
    neutral_point_x = stability_schedule[-1]["neutral_point_x"]
    cl_alpha = stability_schedule[-1]["dCL_dalpha_per_radian"]
    cm_alpha = stability_schedule[-1]["dCM_dalpha_per_radian_about_source_CG"]
    flight_bounds = (np.deg2rad(-2.0), np.deg2rad(14.0))
    control_bounds = (np.deg2rad(-25.0), np.deg2rad(25.0))
    lower = jnp.asarray([flight_bounds[0], control_bounds[0]])
    upper = jnp.asarray([flight_bounds[1], control_bounds[1]])
    midpoint = 0.5 * (lower + upper)
    half_range = 0.5 * (upper - lower)

    def bounded_controls(raw):
        return midpoint + half_range * jnp.tanh(raw)

    def bounded_residual(raw_controls, layout_fraction):
        return calibrated_trim_problem.residual(
            bounded_controls(raw_controls), layout_fraction
        )

    endpoint_reports = {}
    trim_raw_by_fraction = {}
    initial_raw = jnp.zeros((2,))
    for fraction in (0.0, 1.0, 0.5):
        root_result = solve_trim(
            bounded_residual,
            initial_raw,
            jnp.asarray(fraction),
            max_iterations=60,
            tolerance=2.0e-8,
            damping=1.0e-8,
            maximum_step_norm=0.5,
        )
        controls = bounded_controls(root_result.controls)
        evaluation = calibrated_trim_problem.evaluate(
            controls, jnp.asarray(fraction), xp=jnp
        )
        trim_raw_by_fraction[str(fraction)] = root_result.controls
        endpoint_reports[str(fraction)] = {
            "raw_controls": np.asarray(root_result.controls).tolist(),
            "flight_alpha_degrees": float(np.rad2deg(np.asarray(controls[0]))),
            "elevator_or_elevon_degrees": float(np.rad2deg(np.asarray(controls[1]))),
            "CLift": float(np.asarray(evaluation.lift_coefficient)),
            "CL_target": float(np.asarray(evaluation.target_lift_coefficient)),
            "CM": float(np.asarray(evaluation.pitching_moment_coefficient)),
            "CDi": float(np.asarray(evaluation.induced_drag_coefficient)),
            "residual_norm": float(np.asarray(root_result.residual_norm)),
            "converged": bool(np.asarray(root_result.converged)),
        }
        if not bool(np.asarray(root_result.converged)):
            raise AssertionError(
                f"Stability-referenced trim failed at layout fraction {fraction}: "
                f"controls_degrees={np.rad2deg(np.asarray(controls)).tolist()}, "
                f"residual={np.asarray(root_result.residual).tolist()}, "
                f"CG_schedule={cg_schedule.tolist()}, "
                f"neutral_point_schedule={stability_schedule}"
            )

    gradient_initial_raw = trim_raw_by_fraction["0.5"]

    def trimmed_drag_details(layout_fraction):
        root_result = solve_trim(
            bounded_residual,
            gradient_initial_raw,
            layout_fraction,
            max_iterations=60,
            tolerance=2.0e-8,
            damping=1.0e-8,
            maximum_step_norm=0.5,
        )
        controls = bounded_controls(root_result.controls)
        evaluation = calibrated_trim_problem.evaluate(
            controls, layout_fraction, xp=jnp
        )
        jacobian = jax.jacfwd(
            lambda raw: bounded_residual(raw, layout_fraction)
        )(root_result.controls)
        return {
            "drag": float(np.asarray(evaluation.induced_drag_coefficient)),
            "converged": bool(np.asarray(root_result.converged)),
            "raw_controls": np.asarray(root_result.controls).tolist(),
            "physical_controls_degrees": np.rad2deg(
                np.asarray(controls)
            ).tolist(),
            "residual": np.asarray(root_result.residual).tolist(),
            "residual_norm": float(np.asarray(root_result.residual_norm)),
            "jacobian": np.asarray(jacobian).tolist(),
            "jacobian_condition_number": float(
                np.linalg.cond(np.asarray(jacobian, dtype=float))
            ),
        }

    def trimmed_drag(layout_fraction):
        root_result = solve_trim(
            bounded_residual,
            gradient_initial_raw,
            layout_fraction,
            max_iterations=60,
            tolerance=2.0e-8,
            damping=1.0e-8,
            maximum_step_norm=0.5,
        )
        controls = bounded_controls(root_result.controls)
        return calibrated_trim_problem.evaluate(
            controls, layout_fraction, xp=jnp
        ).induced_drag_coefficient

    layout = jnp.asarray(0.47)
    automatic = jax.grad(trimmed_drag)(layout)
    step = 1.0e-3
    minus_details = trimmed_drag_details(layout - step)
    center_details = trimmed_drag_details(layout)
    plus_details = trimmed_drag_details(layout + step)
    if not all(
        details["converged"]
        for details in (minus_details, center_details, plus_details)
    ):
        raise AssertionError(
            "Trimmed-gradient finite-difference probes did not all converge: "
            f"minus={minus_details}, center={center_details}, plus={plus_details}"
        )
    finite = (
        plus_details["drag"] - minus_details["drag"]
    ) / (2.0 * step)
    try:
        np.testing.assert_allclose(
            np.asarray(automatic), np.asarray(finite),
            rtol=3.0e-2, atol=2.0e-4,
        )
    except AssertionError as error:
        raise AssertionError(
            f"Implicit trim gradient mismatch: automatic={float(automatic)}, "
            f"finite_difference={float(finite)}, "
            f"minus={minus_details}, center={center_details}, plus={plus_details}"
        ) from error

    wing_a = vehicle_737.wings["main_wing"]
    wing_b = vehicle_bwb.wings["main_wing"]
    report = {
        "solver": "native RCAIDE VLM with local-neutral-point CG reference and implicit trim",
        "source_vehicle_data": {
            "737": {
                "vehicle_reference_area": float(vehicle_737.reference_area),
                "main_wing_reference_area": float(wing_a.areas.reference),
                "main_wing_span": float(wing_a.spans.projected),
                "main_wing_MAC": float(wing_a.chords.mean_aerodynamic),
                "source_CG": cg_a.tolist(),
            },
            "BWB": {
                "vehicle_reference_area": float(vehicle_bwb.reference_area),
                "main_wing_reference_area": float(wing_b.areas.reference),
                "main_wing_span": float(wing_b.spans.projected),
                "main_wing_MAC": float(wing_b.chords.mean_aerodynamic),
                "main_wing_aerodynamic_center": np.asarray(
                    wing_b.aerodynamic_center, dtype=float
                ).tolist(),
                "source_CG": cg_b_source.tolist(),
                "reference_area_to_wing_area_ratio": float(
                    vehicle_bwb.reference_area / wing_b.areas.reference
                ),
            },
        },
        "BWB_local_stability": {
            "dCL_dalpha_per_radian": cl_alpha,
            "dCM_dalpha_per_radian_about_source_CG": cm_alpha,
            "estimated_neutral_point_x": neutral_point_x,
            "source_static_margin_fraction_MAC": float(
                (neutral_point_x - cg_b_source[0]) / ref_b[2]
            ),
            "calibrated_static_margin_fraction_MAC": static_margin_fraction,
            "calibrated_CG": cg_b_calibrated.tolist(),
            "layout_dependent_CG_schedule": stability_schedule,
            "scheduled_CG_x": cg_schedule.tolist(),
        },
        "control_allocation": {
            "strategy": "maximum-authority actuator mix constrained orthogonal to flight-alpha trim response",
            "target_surface_tags": list(target_control_tags),
            "target_elevon_tags": list(target_elevon_tags),
            "weights": allocation.weights.tolist(),
            "source_737_control_effectiveness": source_control_effectiveness.tolist(),
            "BWB_flight_effectiveness": flight_effectiveness.tolist(),
            "BWB_individual_control_effectiveness": control_effectiveness_matrix.tolist(),
            "BWB_predicted_allocated_effectiveness": allocation.combined_effectiveness.tolist(),
            "BWB_realized_allocated_effectiveness": realized_control_effectiveness.tolist(),
            "maximum_independent_authority": allocation.authority,
            "predicted_trim_jacobian_determinant": allocation.determinant,
            "predicted_trim_jacobian_condition_number": allocation.condition_number,
            "realized_trim_jacobian_condition_number": allocation_condition_number,
        },
        "calibrated_layout_trim": endpoint_reports,
        "gradient_layout_fraction": float(layout),
        "jax_trimmed_CDi_gradient": float(np.asarray(automatic)),
        "finite_difference_trimmed_CDi_gradient": float(np.asarray(finite)),
        "gradient_absolute_error": float(np.abs(np.asarray(automatic - finite))),
        "gradient_trim_diagnostics": {
            "minus": minus_details,
            "center": center_details,
            "plus": plus_details,
        },
        "passed": True,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
