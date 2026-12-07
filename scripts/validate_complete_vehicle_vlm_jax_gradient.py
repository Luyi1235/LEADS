"""Finite-difference check of JAX gradients through complete-vehicle native VLM."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vehicle", choices=("737", "bwb"), required=True)
    parser.add_argument("--n-spanwise", type=int, default=16)
    parser.add_argument("--n-chordwise", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.43)
    parser.add_argument("--step", type=float, default=1.0e-3)
    parser.add_argument("--alpha-deg", type=float, default=3.0)
    parser.add_argument("--mach", type=float, default=0.30)
    parser.add_argument("--speed", type=float, default=102.0)
    parser.add_argument("--gradient-tolerance", type=float, default=2.0e-2)
    parser.add_argument("--absolute-tolerance", type=float, default=5.0e-5)
    return parser.parse_args()


def _center_of_gravity(vehicle):
    value = np.asarray(vehicle.mass_properties.center_of_gravity, dtype=float)
    if value.size < 3:
        raise ValueError("Vehicle center_of_gravity must contain XYZ coordinates.")
    result = value.reshape(-1, 3)[0]
    if not np.all(np.isfinite(result)):
        raise ValueError("Vehicle center_of_gravity must be finite.")
    return result


def _make_conditions(Data, args):
    conditions = Data()
    conditions.aerodynamics = Data()
    conditions.aerodynamics.angles = Data()
    conditions.aerodynamics.angles.alpha = np.array(
        [[np.deg2rad(args.alpha_deg)]]
    )
    conditions.aerodynamics.angles.beta = np.zeros((1, 1))
    conditions.freestream = Data()
    conditions.freestream.mach_number = np.array([[args.mach]], dtype=float)
    conditions.freestream.velocity = np.array([[args.speed]], dtype=float)
    conditions.static_stability = Data()
    conditions.static_stability.pitch_rate = np.zeros((1, 1))
    conditions.static_stability.roll_rate = np.zeros((1, 1))
    conditions.static_stability.yaw_rate = np.zeros((1, 1))
    return conditions


def _make_settings(Data, args):
    settings = Data()
    settings.leading_edge_suction_multiplier = 1.0
    settings.use_VORLAX_matrix_calculation = False
    settings.use_surrogate = False
    settings.horizontal_tail_dynamic_pressure_ratio = 0.92
    return settings


def _perturb_geometry(geometry):
    """Create a smooth, topology-preserving shape target for gradient checks."""
    from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch
    from cross_layout_morphing.geometry.sections import SectionedSurface

    patches = {}
    for patch_id in geometry.patch_ids:
        patch = geometry.patches[patch_id]
        points = np.array(patch.surface.points, dtype=float, copy=True)
        span = np.asarray(patch.surface.span_eta)[:, None]
        curve = np.asarray(patch.surface.curve_eta)[None, :]
        points[:, :, 0] += 0.02 * span * curve
        points[:, :, 2] += 0.003 * span * curve
        surface = SectionedSurface(
            patch.surface.span_eta,
            patch.surface.curve_eta,
            points,
        )
        patches[patch_id] = SurfacePatch(
            patch_id=patch.patch_id,
            role=patch.role,
            surface=surface,
            parent_id=patch.parent_id,
            component_id=patch.component_id,
            side=patch.side,
            symmetric=patch.symmetric,
            vortex_lift=patch.vortex_lift,
        )
    return AircraftGeometry(patches)


def _compare(automatic, finite_difference, *, relative_tolerance, absolute_tolerance):
    automatic = np.asarray(automatic, dtype=float).reshape(-1)
    finite_difference = np.asarray(finite_difference, dtype=float).reshape(-1)
    absolute_error = np.abs(automatic - finite_difference)
    relative_error = absolute_error / np.maximum(np.abs(finite_difference), 1.0e-8)
    passed = np.all(
        absolute_error
        <= absolute_tolerance
        + relative_tolerance * np.abs(finite_difference)
    )
    return {
        "jax_gradient": automatic.tolist(),
        "finite_difference": finite_difference.tolist(),
        "absolute_error": absolute_error.tolist(),
        "relative_error": relative_error.tolist(),
        "passed": bool(passed),
    }


def main() -> int:
    args = _parse_args()
    if args.n_spanwise < 2 or args.n_chordwise < 2:
        raise SystemExit("Use at least two spanwise and chordwise panels per surface.")
    if not 0.0 < args.alpha < 1.0:
        raise SystemExit("--alpha must lie strictly inside (0, 1).")
    if not np.isfinite(args.step) or args.step <= 0.0:
        raise SystemExit("--step must be finite and positive.")
    if args.alpha - args.step < 0.0 or args.alpha + args.step > 1.0:
        raise SystemExit("The finite-difference stencil must remain inside [0, 1].")
    if not 0.0 < args.mach < 1.0:
        raise SystemExit("The native JAX VLM gradient path is subsonic only.")
    if args.speed <= 0.0:
        raise SystemExit("--speed must be positive.")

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

    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    from RCAIDE.Framework.Core import Data
    from RCAIDE.Library.Methods.Geometry.Planform.wing_planform import wing_planform
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM import VLM
    from cross_layout_morphing.adapters import (
        make_native_rcaide_vlm_objective,
        rcaide_vehicle_to_vlm_geometry,
        rcaide_vehicle_vlm_patch_order,
        sectioned_aircraft_to_vlm_distribution,
    )
    from cross_layout_morphing.optimization import MorphOptimizationProblem

    module_name = (
        "VnV.Vehicles.Boeing_737"
        if args.vehicle == "737"
        else "VnV.Vehicles.BWB"
    )
    vehicle = importlib.import_module(module_name).vehicle_setup()
    for wing in vehicle.wings:
        wing_planform(wing)

    geometry_a = rcaide_vehicle_to_vlm_geometry(
        vehicle,
        args.n_spanwise,
        args.n_chordwise,
        cosine_spacing=True,
    )
    geometry_b = _perturb_geometry(geometry_a)
    patch_order = rcaide_vehicle_vlm_patch_order(vehicle)
    conditions = _make_conditions(Data, args)
    settings = _make_settings(Data, args)
    reference_area = float(vehicle.reference_area)
    reference_span = float(vehicle.wings.main_wing.spans.projected)
    reference_chord = reference_area / reference_span
    cg = _center_of_gravity(vehicle)

    def reference_geometry(design, xp, distribution):
        del design, distribution
        return (
            xp.asarray(reference_area),
            xp.asarray(reference_span),
            xp.asarray(reference_chord),
        )

    native_objective = make_native_rcaide_vlm_objective(
        patch_ids=patch_order,
        aircraft_geometry=geometry_a,
        center_of_gravity_a=cg,
        center_of_gravity_b=cg,
        conditions=conditions,
        settings=settings,
        scalarizer=lambda results, design: (
            results.CDrag_induced[0, 0]
            - 0.02 * results.CLift[0, 0]
            + 0.01 * results.CM[0, 0]
        ),
        reference_geometry_provider=reference_geometry,
        Data=Data,
        vlm_solver=VLM,
    )
    problem = MorphOptimizationProblem(
        geometry_a,
        geometry_b,
        native_objective,
        patch_order=patch_order,
        enforce_c0=False,
    )

    def coefficients(design, xp):
        points, _ = problem.geometry_points(design, xp=xp)
        distribution = sectioned_aircraft_to_vlm_distribution(
            geometry_a,
            points,
            n_cases=1,
            xp=xp,
            patch_order=patch_order,
        )
        results = native_objective.evaluate(distribution, design)
        return xp.stack((
            xp.reshape(results.CLift, (-1,))[0],
            xp.reshape(results.CDrag_induced, (-1,))[0],
            xp.reshape(results.CM, (-1,))[0],
        ))

    design = jnp.asarray([args.alpha])
    automatic_coefficients = np.asarray(
        jax.jit(jax.jacfwd(lambda value: coefficients(value, jnp)))(design),
        dtype=float,
    ).reshape(3)
    plus_coefficients = np.asarray(
        coefficients(np.asarray([args.alpha + args.step]), np),
        dtype=float,
    )
    minus_coefficients = np.asarray(
        coefficients(np.asarray([args.alpha - args.step]), np),
        dtype=float,
    )
    finite_difference_coefficients = (
        plus_coefficients - minus_coefficients
    ) / (2.0 * args.step)
    coefficient_report = _compare(
        automatic_coefficients,
        finite_difference_coefficients,
        relative_tolerance=args.gradient_tolerance,
        absolute_tolerance=args.absolute_tolerance,
    )
    coefficient_report["labels"] = ["CLift", "CDrag_induced", "CM"]

    automatic_objective = float(np.asarray(
        jax.jit(jax.grad(
            lambda value: problem.objective(value, xp=jnp)
        ))(design)
    ).reshape(-1)[0])
    plus_objective = float(np.asarray(
        problem.objective(
            np.asarray([args.alpha + args.step]), xp=np
        )
    ))
    minus_objective = float(np.asarray(
        problem.objective(
            np.asarray([args.alpha - args.step]), xp=np
        )
    ))
    finite_difference_objective = (
        plus_objective - minus_objective
    ) / (2.0 * args.step)
    objective_report = _compare(
        [automatic_objective],
        [finite_difference_objective],
        relative_tolerance=args.gradient_tolerance,
        absolute_tolerance=args.absolute_tolerance,
    )

    passed = bool(
        coefficient_report["passed"] and objective_report["passed"]
    )
    print(json.dumps({
        "vehicle": getattr(vehicle, "tag", args.vehicle),
        "upstream_commit": "32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469",
        "patch_order": list(patch_order),
        "patch_count": len(patch_order),
        "panel_count": int(
            args.n_spanwise * args.n_chordwise * len(patch_order)
        ),
        "morph_fraction": args.alpha,
        "finite_difference_step": args.step,
        "coefficients": coefficient_report,
        "combined_native_objective": objective_report,
        "relative_gradient_tolerance": args.gradient_tolerance,
        "absolute_gradient_tolerance": args.absolute_tolerance,
        "passed": passed,
        "scope": (
            "complete fixed-layout wing/tail and simplified fuselage lifting-"
            "plane geometry; native subsonic RCAIDE VLM; no trim or wake coupling"
        ),
    }, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
