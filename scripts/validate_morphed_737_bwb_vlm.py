"""Run the pinned RCAIDE VLM solver on the 737-to-BWB morph sequence.

This is a wing/centerbody camber-surface analysis. The 737 fuselage body-lift
plane, tails, propulsion wakes, viscous drag and structural effects are not
included. Coefficients use a reference area and span derived from the current
morphed lifting patches; compare dimensional trends and document the changing
reference quantities rather than interpreting them as whole-aircraft results.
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


def _cg(vehicle) -> np.ndarray:
    value = np.asarray(vehicle.mass_properties.center_of_gravity, dtype=float)
    if value.size < 3:
        raise ValueError("Vehicle center_of_gravity must contain XYZ coordinates.")
    result = value.reshape(-1, 3)[0]
    if not np.all(np.isfinite(result)):
        raise ValueError("Vehicle center_of_gravity must be finite.")
    return result


def _solver_geometry(Data, aircraft, point_arrays, vehicle_737, vehicle_bwb, alpha):
    from cross_layout_morphing.adapters import sectioned_aircraft_to_vlm_distribution

    vd = sectioned_aircraft_to_vlm_distribution(
        aircraft, point_arrays, n_cases=1, xp=np
    )
    patch_areas = np.asarray(vd.wing_areas[0], dtype=float)
    reference_area = float(np.sum(patch_areas))
    all_points = np.concatenate(
        [np.asarray(point_arrays[key]).reshape(-1, 3) for key in aircraft.patch_ids],
        axis=0,
    )
    y_extent = np.ptp(all_points[:, 1])
    if (
        not np.isfinite(reference_area) or reference_area <= 0.0
        or not np.isfinite(y_extent) or y_extent <= 0.0
    ):
        raise ValueError("Morphed lifting surface has invalid reference area or span.")

    geometry = Data()
    geometry.reference_area = reference_area
    geometry.reference_span = float(y_extent)
    geometry.reference_chord = reference_area / y_extent
    geometry.mass_properties = Data()
    geometry.mass_properties.center_of_gravity = (
        (1.0 - alpha) * _cg(vehicle_737) + alpha * _cg(vehicle_bwb)
    )[None, :]
    geometry.wings = Data()
    for index, patch_id in enumerate(aircraft.patch_ids):
        wing = Data()
        wing.tag = patch_id
        wing.xz_plane_symmetric = False
        wing.areas = Data()
        wing.areas.reference = float(patch_areas[index])
        geometry.wings[patch_id] = wing
    # The canonical morph consists of explicit positive/negative lifting
    # patches. No rotor/network wake coupling is present in this VLM case.
    geometry.networks = []
    return geometry, vd


def _conditions(Data, alpha_deg: float, mach: float, velocity: float):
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body-cutoff-tag", default="Cabin_Wall")
    parser.add_argument("--n-source-spanwise", type=int, default=48)
    parser.add_argument("--n-source-chordwise", type=int, default=12)
    parser.add_argument("--n-centerbody", type=int, default=16)
    parser.add_argument("--n-outer-wing", type=int, default=24)
    parser.add_argument("--n-curve", type=int, default=13)
    parser.add_argument("--n-spanwise-panels", type=int, default=16)
    parser.add_argument("--n-chordwise-panels", type=int, default=6)
    parser.add_argument("--alpha-deg", type=float, default=3.0)
    parser.add_argument("--mach", type=float, default=0.30)
    parser.add_argument("--speed-of-sound", type=float, default=340.0)
    parser.add_argument("--morph-fractions", type=float, nargs="+",
                        default=[0.0, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--fairing-width", type=float, default=0.35)
    args = parser.parse_args()

    if args.n_spanwise_panels < 1 or args.n_chordwise_panels < 1:
        raise SystemExit("VLM panel counts must be positive.")
    if not 0.0 < args.mach < 1.0:
        raise SystemExit("This validation script is limited to subsonic Mach 0<M<1.")
    if not np.isfinite(args.speed_of_sound) or args.speed_of_sound <= 0.0:
        raise SystemExit("--speed-of-sound must be finite and positive.")
    fractions = np.asarray(args.morph_fractions, dtype=float)
    if fractions.ndim != 1 or fractions.size == 0 or not np.all(np.isfinite(fractions)):
        raise SystemExit("At least one finite morph fraction is required.")
    if np.any(fractions < 0.0) or np.any(fractions > 1.0):
        raise SystemExit("Morph fractions must lie in [0, 1].")
    if np.any(np.diff(fractions) < 0.0):
        raise SystemExit("Morph fractions must be supplied in ascending order.")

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
    from cross_layout_morphing.geometry.continuity import (
        c1_constrained_morph_points, aircraft_seam_continuity_metrics,
    )
    from cross_layout_morphing.geometry.fairing import endpoint_preserving_faired_morph_points
    from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch
    from cross_layout_morphing.geometry.sections import SectionedSurface
    from cross_layout_morphing.geometry.quality import assert_aircraft_quality, assert_aircraft_seams_closed
    from cross_layout_morphing.geometry.intersections import assert_no_aircraft_self_intersections
    from cross_layout_morphing.geometry.patch_intersections import assert_no_cross_patch_intersections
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
        vehicle_737,
        vehicle_bwb,
        bwb_body_cutoff_segment_tag=args.body_cutoff_tag,
        n_source_spanwise_panels=args.n_source_spanwise,
        n_source_chordwise_panels=args.n_source_chordwise,
        n_span_centerbody=args.n_centerbody,
        n_span_outer_wing=args.n_outer_wing,
        n_curve=args.n_curve,
    )
    speed = args.mach * args.speed_of_sound
    conditions = _conditions(Data, args.alpha_deg, args.mach, speed)
    settings = Data()
    settings.leading_edge_suction_multiplier = 1.0
    settings.use_VORLAX_matrix_calculation = False
    settings.use_surrogate = False
    settings.horizontal_tail_dynamic_pressure_ratio = 1.0

    reports = []
    for alpha in fractions:
        alpha_value = float(alpha)
        seams = build_737_bwb_patch_seams(
            aircraft_737, aircraft_bwb, alpha_value
        )
        linear_points = morph_aircraft_points(
            aircraft_737, aircraft_bwb, alpha_value, xp=np
        )
        c1_points = c1_constrained_morph_points(
            aircraft_737, aircraft_bwb, seams, alpha_value, xp=np
        )
        maximum_c1_displacement = max(
            float(np.max(np.linalg.norm(
                np.asarray(c1_points[patch_id])
                - np.asarray(linear_points[patch_id]),
                axis=-1,
            )))
            for patch_id in aircraft_737.patch_ids
        )

        faired_points = endpoint_preserving_faired_morph_points(
            aircraft_737, aircraft_bwb, seams, alpha_value, width=args.fairing_width
        )
        variants = {}
        for variant, point_arrays in (
            ("linear", linear_points),
            ("c1_constrained", c1_points),
            ("endpoint_preserving_fairing", faired_points),
        ):
            candidate = AircraftGeometry({
                key: SurfacePatch(
                    patch_id=key, role=patch.role, parent_id=patch.parent_id,
                    surface=SectionedSurface(
                        patch.surface.span_eta, patch.surface.curve_eta, point_arrays[key]
                    ),
                )
                for key, patch in aircraft_737.patches.items()
            })
            assert_aircraft_quality(candidate)
            assert_aircraft_seams_closed(candidate, seams)
            assert_no_aircraft_self_intersections(candidate)
            assert_no_cross_patch_intersections(candidate, seams=seams)
            continuity = aircraft_seam_continuity_metrics(candidate, seams)
            geometry, vd = _solver_geometry(
                Data, aircraft_737, point_arrays,
                vehicle_737, vehicle_bwb, alpha_value,
            )
            results = VLM(conditions, settings, geometry, VD=vd)
            scalar_fields = ("CLift", "CDrag_induced", "CM", "CY", "CZ", "CX")
            coefficients = {}
            for field in scalar_fields:
                value = np.asarray(getattr(results, field), dtype=float).reshape(-1)
                if value.size != 1 or not np.all(np.isfinite(value)):
                    raise RuntimeError(
                        f"RCAIDE VLM returned invalid {field} for {variant} "
                        f"geometry at alpha={alpha_value:g}: {value}"
                    )
                coefficients[field] = float(value[0])
            if coefficients["CDrag_induced"] < -1.0e-8:
                raise RuntimeError(
                    f"RCAIDE VLM returned negative induced drag for {variant} "
                    f"geometry at alpha={alpha_value:g}: "
                    f"{coefficients['CDrag_induced']}"
                )
            variants[variant] = {
                "reference_area_m2": geometry.reference_area,
                "reference_span_m": geometry.reference_span,
                "reference_chord_m": geometry.reference_chord,
                "panel_count": int(vd.n_cp),
                "lifting_patch_count": int(vd.n_w),
                "coefficients": coefficients,
                "lift_area_m2": geometry.reference_area * coefficients["CLift"],
                "induced_drag_area_m2": geometry.reference_area * coefficients["CDrag_induced"],
                "geometry_diagnostics": {
                    "maximum_displacement_m": max(
                        float(np.max(np.linalg.norm(point_arrays[k]-linear_points[k], axis=-1)))
                        for k in candidate.patch_ids
                    ),
                    "maximum_cross_relative_mismatch": max(
                        m.maximum_cross_relative_mismatch for m in continuity.values()
                    ),
                    "c1_screen_passed": all(m.is_c1 for m in continuity.values()),
                    "g1_screen_passed": all(m.is_g1 for m in continuity.values()),
                    "maximum_tangent_plane_angle_deg": max(
                        (m.maximum_tangent_plane_angle_deg for m in continuity.values()
                         if m.maximum_tangent_plane_angle_deg is not None), default=None
                    ),
                    "degenerate_tangent_samples": sum(
                        m.degenerate_tangent_sample_count for m in continuity.values()
                    ),
                    "geometry_checks_passed": True,
                },
            }
        reports.append({
            "morph_fraction": alpha_value,
            "c1_projection_maximum_point_displacement_m": maximum_c1_displacement,
            "variants": variants,
        })

    print(json.dumps({
        "solver": "pinned RCAIDE native VLM",
        "fairing_width": args.fairing_width,
        "vehicle_pair": {
            "from": getattr(vehicle_737, "tag", "737"),
            "to": getattr(vehicle_bwb, "tag", "BWB"),
            "bwb_body_cutoff_segment": args.body_cutoff_tag,
        },
        "reference_pair_metadata": {
            key: value for key, value in vars(metadata).items()
        },
        "flight_condition": {
            "alpha_deg": args.alpha_deg,
            "mach": args.mach,
            "velocity_m_s": speed,
            "speed_of_sound_m_s": args.speed_of_sound,
        },
        "scope": (
            "Four explicit wing/centerbody camber-surface patches only. "
            "No fuselage body-lift plane, horizontal/vertical tails, rotor wakes, "
            "viscous/profile drag, trim, aeroelasticity or structural loads."
        ),
        "results": reports,
        "passed": len(reports) == len(fractions),
        "interpretation": (
            "Linear, local C1-projected and endpoint-preserving faired candidates "
            "are solved at each requested fraction. Coefficient changes are a "
            "sensitivity comparison for this four-patch camber-surface model; "
            "they do not establish whole-aircraft aerodynamic equivalence, "
            "physical OML validity or a trimmed flight condition."
        ),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
