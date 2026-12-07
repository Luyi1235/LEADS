"""Verify automatic differentiation through the pinned native RCAIDE VLM.

This integration check differentiates the subsonic native VLM coefficient
solution with respect to the cross-layout morph fraction. It uses the
sectioned-lattice adapter and a positional C0 seam projection. C1 projection
is deliberately excluded here because the cutoff-dependent derivative scales
must be passed as dynamic JAX values before that combined path can be claimed.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np


def _load_vehicle(module_name: str):
    return importlib.import_module(module_name).vehicle_setup()


def _center_of_gravity(vehicle) -> np.ndarray:
    value = np.asarray(vehicle.mass_properties.center_of_gravity, dtype=float)
    if value.size < 3:
        raise ValueError("Vehicle center_of_gravity must contain XYZ coordinates.")
    result = value.reshape(-1, 3)[0]
    if not np.all(np.isfinite(result)):
        raise ValueError("Vehicle center_of_gravity must be finite.")
    return result


def _conditions(Data, alpha_deg: float, mach: float, speed: float):
    conditions = Data()
    conditions.aerodynamics = Data()
    conditions.aerodynamics.angles = Data()
    conditions.aerodynamics.angles.alpha = np.array([[np.deg2rad(alpha_deg)]])
    conditions.aerodynamics.angles.beta = np.zeros((1, 1))
    conditions.freestream = Data()
    conditions.freestream.mach_number = np.array([[mach]], dtype=float)
    conditions.freestream.velocity = np.array([[speed]], dtype=float)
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


def _native_coefficients(
    alpha,
    *,
    xp,
    native_objective,
    aircraft_a,
    aircraft_b,
    seams,
    metadata,
    project_c1,
):
    from cross_layout_morphing.adapters import sectioned_aircraft_to_vlm_distribution
    from cross_layout_morphing.geometry.constraints import (
        seam_c1_constrained_morph_points,
        seam_constrained_morph_points,
    )
    from cross_layout_morphing.reference_cases import build_737_bwb_seam_scales

    if project_c1:
        transverse_scales = build_737_bwb_seam_scales(
            metadata, alpha, xp=xp
        )
        points = seam_c1_constrained_morph_points(
            aircraft_a, aircraft_b, seams, alpha,
            xp=xp, transverse_scales=transverse_scales,
        )
    else:
        points = seam_constrained_morph_points(
            aircraft_a, aircraft_b, seams, alpha, xp=xp
        )
    vd = sectioned_aircraft_to_vlm_distribution(
        aircraft_a, points, n_cases=1, xp=xp
    )
    results = native_objective.evaluate(
        vd, xp.reshape(xp.asarray(alpha), (1,))
    )
    return xp.stack(
        (
            xp.reshape(results.CLift, (-1,))[0],
            xp.reshape(results.CDrag_induced, (-1,))[0],
            xp.reshape(results.CM, (-1,))[0],
        )
    )

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body-cutoff-tag", default="fuselage_section_3")
    parser.add_argument("--project-c1", action="store_true")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--step", type=float, default=1.0e-3)
    parser.add_argument("--alpha-deg", type=float, default=3.0)
    parser.add_argument("--mach", type=float, default=0.30)
    parser.add_argument("--speed-of-sound", type=float, default=340.0)
    parser.add_argument("--n-source-spanwise", type=int, default=20)
    parser.add_argument("--n-source-chordwise", type=int, default=6)
    parser.add_argument("--n-centerbody", type=int, default=6)
    parser.add_argument("--n-outer-wing", type=int, default=6)
    parser.add_argument("--n-curve", type=int, default=5)
    parser.add_argument("--gradient-tolerance", type=float, default=2.0e-2)
    args = parser.parse_args()

    if not 0.0 < args.alpha < 1.0:
        raise SystemExit("--alpha must lie strictly inside (0, 1) for central differences.")
    if not np.isfinite(args.step) or args.step <= 0.0:
        raise SystemExit("--step must be finite and positive.")
    if args.alpha - args.step < 0.0 or args.alpha + args.step > 1.0:
        raise SystemExit("The finite-difference stencil must remain inside [0, 1].")
    if not 0.0 < args.mach < 1.0:
        raise SystemExit("This JAX VLM gradient check is limited to subsonic Mach.")
    if not np.isfinite(args.speed_of_sound) or args.speed_of_sound <= 0.0:
        raise SystemExit("--speed-of-sound must be finite and positive.")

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
    from cross_layout_morphing.adapters import make_native_rcaide_vlm_objective
    from cross_layout_morphing.optimization import MorphOptimizationProblem
    from cross_layout_morphing.reference_cases import (
        build_737_bwb_reference_pair,
        build_737_bwb_seam_map,
        build_737_bwb_seam_scales,
    )

    vehicle_737 = _load_vehicle("VnV.Vehicles.Boeing_737")
    vehicle_bwb = _load_vehicle("VnV.Vehicles.BWB")
    for vehicle in (vehicle_737, vehicle_bwb):
        for wing in vehicle.wings:
            wing_planform(wing)

    aircraft_a, aircraft_b, metadata = build_737_bwb_reference_pair(
        vehicle_737,
        vehicle_bwb,
        bwb_body_cutoff_segment_tag=args.body_cutoff_tag,
        n_source_spanwise_panels=args.n_source_spanwise,
        n_source_chordwise_panels=args.n_source_chordwise,
        n_span_centerbody=args.n_centerbody,
        n_span_outer_wing=args.n_outer_wing,
        n_curve=args.n_curve,
        cosine_spacing=True,
    )
    # C0 projection uses only the edge topology. The scale values are not used
    # by positional seam closure and therefore remain static in this JAX test.
    seams = build_737_bwb_seam_map(
        metadata, layout="morph", alpha=args.alpha
    )
    speed = args.mach * args.speed_of_sound
    conditions = _conditions(
        Data, args.alpha_deg, args.mach, speed
    )
    settings = _settings(Data)
    cg_a = _center_of_gravity(vehicle_737)
    cg_b = _center_of_gravity(vehicle_bwb)
    native_objective = make_native_rcaide_vlm_objective(
        patch_ids=aircraft_a.patch_ids,
        center_of_gravity_a=cg_a,
        center_of_gravity_b=cg_b,
        conditions=conditions,
        settings=settings,
        scalarizer=lambda results, design: results.CLift[0, 0],
        Data=Data,
        vlm_solver=VLM,
    )
    seam_scale_provider = lambda alpha, xp: build_737_bwb_seam_scales(
        metadata, alpha, xp=xp
    )
    optimization_problem = MorphOptimizationProblem(
        aircraft_a,
        aircraft_b,
        native_objective,
        seams=seams,
        seam_scale_provider=seam_scale_provider,
        enforce_c0=True,
        project_c1=args.project_c1,
        length_scale=50.0,
    )

    def coefficients(alpha):
        return _native_coefficients(
            alpha,
            xp=jnp,
            native_objective=native_objective,
            aircraft_a=aircraft_a,
            aircraft_b=aircraft_b,
            seams=seams,
            metadata=metadata,
            project_c1=args.project_c1,
        )

    compiled_jacobian = jax.jit(jax.jacfwd(coefficients))
    automatic = np.asarray(compiled_jacobian(jnp.asarray(args.alpha)), dtype=float)

    plus = np.asarray(
        _native_coefficients(
            args.alpha + args.step,
            xp=np,
            native_objective=native_objective,
            aircraft_a=aircraft_a,
            aircraft_b=aircraft_b,
            seams=seams,
            metadata=metadata,
            project_c1=args.project_c1,
        ),
        dtype=float,
    )
    minus = np.asarray(
        _native_coefficients(
            args.alpha - args.step,
            xp=np,
            native_objective=native_objective,
            aircraft_a=aircraft_a,
            aircraft_b=aircraft_b,
            seams=seams,
            metadata=metadata,
            project_c1=args.project_c1,
        ),
        dtype=float,
    )
    finite_difference = (plus - minus) / (2.0 * args.step)
    absolute_error = np.abs(automatic - finite_difference)

    def optimization_objective(design, xp):
        return optimization_problem.objective(design, xp=xp)

    optimization_gradient = np.asarray(
        jax.jit(jax.grad(
            lambda design: optimization_objective(design, jnp)
        ))(jnp.asarray([args.alpha])),
        dtype=float,
    )[0]
    optimization_plus = float(np.asarray(
        optimization_objective(
            np.asarray([args.alpha + args.step]), np
        )
    ))
    optimization_minus = float(np.asarray(
        optimization_objective(
            np.asarray([args.alpha - args.step]), np
        )
    ))
    optimization_finite_difference = (
        optimization_plus - optimization_minus
    ) / (2.0 * args.step)
    optimization_absolute_error = abs(
        optimization_gradient - optimization_finite_difference
    )
    optimization_relative_error = optimization_absolute_error / max(
        abs(optimization_finite_difference), 1.0e-8
    )
    optimization_passed = bool(
        np.isfinite(optimization_gradient)
        and np.isfinite(optimization_finite_difference)
        and optimization_absolute_error
        <= args.gradient_tolerance * max(
            abs(optimization_finite_difference), 1.0e-5
        )
    )
    relative_error = absolute_error / np.maximum(
        np.abs(finite_difference), 1.0e-8
    )
    labels = ("CLift", "CDrag_induced", "CM")
    metrics = {
        label: {
            "jax_gradient": float(automatic[index]),
            "finite_difference": float(finite_difference[index]),
            "absolute_error": float(absolute_error[index]),
            "relative_error": float(relative_error[index]),
        }
        for index, label in enumerate(labels)
    }
    passed = bool(
        optimization_passed
        and np.all(np.isfinite(automatic))
        and np.all(np.isfinite(finite_difference))
        and np.all(
            absolute_error
            <= args.gradient_tolerance * np.maximum(
                np.abs(finite_difference), 1.0e-5
            )
        )
    )
    report = {
        "solver": "pinned RCAIDE native VLM with JAX geometry differentiation",
        "upstream_commit": "32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469",
        "bwb_body_cutoff_segment": args.body_cutoff_tag,
        "morph_fraction": args.alpha,
        "finite_difference_step": args.step,
        "panel_count": int(
            (args.n_centerbody - 1) * (args.n_curve - 1) * 2
            + (args.n_outer_wing - 1) * (args.n_curve - 1) * 2
        ),
        "c0_seam_projection": True,
        "c1_projection": args.project_c1,
        "coefficients": metrics,
        "optimization_problem_gradient": {
            "jax_gradient": float(optimization_gradient),
            "finite_difference": float(optimization_finite_difference),
            "absolute_error": float(optimization_absolute_error),
            "relative_error": float(optimization_relative_error),
            "passed": optimization_passed,
        },
        "relative_error_tolerance": args.gradient_tolerance,
        "passed": passed,
        "interpretation": (
            "Gradient through the pinned subsonic RCAIDE VLM geometry path "
            "matches central finite differences at this discretization."
            if passed else
            "The native VLM gradient did not meet the finite-difference "
            "tolerance; inspect per-coefficient errors before using it."
        ),
    }
    print(json.dumps(report, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
