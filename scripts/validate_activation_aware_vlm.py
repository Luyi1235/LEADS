"""Validate activation-aware circulation against native 737 and BWB VLM endpoints."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np


def _cg(vehicle):
    value = np.asarray(vehicle.mass_properties.center_of_gravity, dtype=float)
    return value.reshape(-1, 3)[0]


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


def _reference_values(vehicle):
    wing = vehicle.wings["main_wing"]
    area = float(vehicle.reference_area)
    span = float(wing.spans.projected)
    return area, span, area / span


def _coefficients(results, xp):
    return xp.stack((
        xp.reshape(results.CLift, (-1,))[0],
        xp.reshape(results.CDrag_induced, (-1,))[0],
        xp.reshape(results.CM, (-1,))[0],
    ))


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
        make_native_rcaide_vlm_objective,
        panel_activation_from_patch_weights,
        strip_activation_from_panel_weights,
        rcaide_vehicle_vlm_patch_order,
        sectioned_aircraft_to_vlm_distribution,
    )
    from cross_layout_morphing.reference_cases import (
        build_737_bwb_whole_vehicle_transition,
        whole_vehicle_vlm_patch_order,
    )

    vehicles = [
        importlib.import_module("VnV.Vehicles.Boeing_737").vehicle_setup(),
        importlib.import_module("VnV.Vehicles.BWB").vehicle_setup(),
    ]
    for vehicle in vehicles:
        for wing in vehicle.wings:
            wing_planform(wing)

    vehicle_a, vehicle_b = vehicles
    pair = build_737_bwb_whole_vehicle_transition(
        vehicle_a, vehicle_b, n_spanwise_panels=8, n_chordwise_panels=4
    )
    patch_order = whole_vehicle_vlm_patch_order()
    if set(patch_order) != set(pair.source.patch_ids):
        raise AssertionError("Canonical whole-vehicle patch order is incomplete.")

    conditions = _conditions(Data)
    settings = _settings(Data)
    reference_a, reference_b = _reference_values(vehicle_a), _reference_values(vehicle_b)
    cg_a, cg_b = _cg(vehicle_a), _cg(vehicle_b)

    def make_native_endpoint(vehicle, geometry, reference, cg):
        order = rcaide_vehicle_vlm_patch_order(vehicle)
        objective = make_native_rcaide_vlm_objective(
            patch_ids=order, center_of_gravity_a=cg, center_of_gravity_b=cg,
            conditions=conditions, settings=settings,
            scalarizer=lambda result, design: result.CLift[0, 0],
            aircraft_geometry=geometry,
            reference_geometry_provider=lambda design, xp, distribution: tuple(
                xp.asarray(value) for value in reference
            ),
            Data=Data, vlm_solver=VLM,
        )
        distribution = sectioned_aircraft_to_vlm_distribution(geometry, patch_order=order)
        return objective.evaluate(distribution, np.array([0.0]))

    native_a = make_native_endpoint(vehicle_a, pair.native_source, reference_a, cg_a)
    native_b = make_native_endpoint(vehicle_b, pair.native_target, reference_b, cg_b)

    def activation_provider(design, xp):
        return pair.evaluate(xp.asarray(design)[0], xp=xp).activation_weights

    area_a, span_a, chord_a = reference_a
    area_b, span_b, chord_b = reference_b

    def morph_reference(design, xp, distribution):
        alpha = xp.asarray(design)[0]
        return (
            area_a + alpha * (area_b - area_a),
            span_a + alpha * (span_b - span_a),
            chord_a + alpha * (chord_b - chord_a),
        )

    morph_objective = make_activation_aware_native_rcaide_vlm_objective(
        patch_activation_provider=activation_provider,
        patch_ids=patch_order,
        center_of_gravity_a=cg_a, center_of_gravity_b=cg_b,
        conditions=conditions, settings=settings,
        scalarizer=lambda result, design: result.CLift[0, 0],
        aircraft_geometry=pair.source,
        reference_geometry_provider=morph_reference,
        Data=Data, vlm_solver=VLM,
    )

    def evaluate(alpha, xp):
        state = pair.evaluate(alpha, xp=xp)
        distribution = sectioned_aircraft_to_vlm_distribution(
            pair.source, state.points, xp=xp, patch_order=patch_order
        )
        result = morph_objective.evaluate(
            distribution, xp.reshape(xp.asarray(alpha), (1,))
        )
        return result, _coefficients(result, xp), distribution, state

    endpoint_reports = {}
    for layout, alpha, native in (("737", 0.0, native_a), ("BWB", 1.0, native_b)):
        result, coeff, distribution, state = evaluate(alpha, np)
        native_coeff = _coefficients(native, np)
        error = np.abs(np.asarray(coeff) - np.asarray(native_coeff))
        np.testing.assert_allclose(coeff, native_coeff, rtol=3.e-6, atol=3.e-7)
        activation = panel_activation_from_patch_weights(
            distribution, patch_order, state.activation_weights
        )
        gamma = np.asarray(result.gamma).reshape(-1)
        inactive = np.asarray(activation) == 0.0
        max_inactive_gamma = float(np.max(np.abs(gamma[inactive]))) if np.any(inactive) else 0.0
        if max_inactive_gamma > 1.e-12:
            raise AssertionError(f"{layout}: inactive panels carry nonzero circulation.")
        strip_activation = strip_activation_from_panel_weights(distribution, activation)
        inactive_strips = np.asarray(strip_activation) == 0.0
        leading_flags = np.asarray(result.VD.exposed_leading_edge_flag)
        max_inactive_leading_flag = float(np.max(np.abs(leading_flags[:, inactive_strips]))) if np.any(inactive_strips) else 0.0
        if max_inactive_leading_flag > 1.e-12:
            raise AssertionError(f"{layout}: inactive strips retain leading-edge suction exposure.")
        endpoint_reports[layout] = {
            "native_coefficients_CL_CDi_CM": np.asarray(native_coeff).tolist(),
            "activation_aware_coefficients_CL_CDi_CM": np.asarray(coeff).tolist(),
            "absolute_error": error.tolist(),
            "inactive_panel_count": int(np.count_nonzero(inactive)),
            "max_inactive_circulation": max_inactive_gamma,
            "inactive_strip_count": int(np.count_nonzero(inactive_strips)),
            "max_inactive_leading_edge_flag": max_inactive_leading_flag,
        }

    samples = []
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        result, coeff, distribution, state = evaluate(alpha, np)
        values = np.asarray(coeff, dtype=float)
        if not np.all(np.isfinite(values)):
            raise AssertionError(f"Non-finite VLM coefficients at alpha={alpha}.")
        samples.append({
            "alpha": alpha, "CL_CDi_CM": values.tolist(),
            "gamma_norm": float(np.linalg.norm(np.asarray(result.gamma))),
            "min_activation": float(min(float(v) for v in state.activation_weights.values())),
            "max_activation": float(max(float(v) for v in state.activation_weights.values())),
        })

    alpha0, step = 0.5, 1.e-3
    def coefficient_function(alpha):
        return evaluate(alpha, jnp)[1]
    automatic = np.asarray(jax.jit(jax.jacfwd(coefficient_function))(jnp.asarray(alpha0)))
    plus = np.asarray(coefficient_function(alpha0 + step))
    minus = np.asarray(coefficient_function(alpha0 - step))
    finite = (plus - minus) / (2.0 * step)
    gradient_error = np.abs(automatic - finite)
    np.testing.assert_allclose(automatic, finite, rtol=3.e-2, atol=3.e-4)

    print(json.dumps({
        "solver": "pinned RCAIDE native VLM with activation-aware circulation matrix",
        "upstream_commit": "32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469",
        "canonical_patch_order": list(patch_order),
        "endpoint_regression": endpoint_reports,
        "morph_samples": samples,
        "jax_gradient_at_alpha_0_5": {
            "automatic": automatic.tolist(),
            "finite_difference": finite.tolist(),
            "absolute_error": gradient_error.tolist(),
        },
        "passed": True,
    }, indent=2))


if __name__ == "__main__":
    main()
