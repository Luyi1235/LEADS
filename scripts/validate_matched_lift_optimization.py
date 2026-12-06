"""Search cross-layout and outer-wing twist at fixed lift using native RCAIDE.

Run from the repository with the pinned RCAIDE submodule installed.
The comparison is untrimmed, inviscid and restricted to four camber patches.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-lift-area", type=float, default=70.0,
                        help="Target L/q in square metres, common to every design.")
    parser.add_argument("--fractions", type=float, nargs="+", default=[0, .25, .5, .75, 1])
    parser.add_argument("--twists", type=float, nargs="+", default=[-2, 0, 2])
    parser.add_argument("--n-centerbody", type=int, default=16)
    parser.add_argument("--n-outer-wing", type=int, default=24)
    parser.add_argument("--n-curve", type=int, default=13)
    parser.add_argument("--fairing-width", type=float, default=.35)
    parser.add_argument("--max-g1-angle", type=float, default=10.0)
    parser.add_argument("--max-displacement", type=float, default=1.0)
    args = parser.parse_args()
    if not np.isfinite(args.target_lift_area) or args.target_lift_area <= 0:
        parser.error("target lift area must be positive and finite")
    if not np.isfinite(args.max_g1_angle) or not 0 <= args.max_g1_angle < 90:
        parser.error("G1 angle limit must be in [0, 90)")
    if not np.isfinite(args.max_displacement) or args.max_displacement <= 0:
        parser.error("displacement limit must be positive and finite")

    root = Path(__file__).resolve().parents[1]
    upstream = root / "upstream" / "RCAIDE_LEADS"
    if not (upstream / "RCAIDE").is_dir():
        raise SystemExit("Install the pinned RCAIDE submodule first.")
    sys.path.insert(0, str(upstream))
    sys.path.insert(0, str(root))

    from RCAIDE.Library.Methods.Geometry.Planform.wing_planform import wing_planform
    from validate_morphed_737_bwb_vlm import _load_vehicle, _cg
    from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch, morph_aircraft_points
    from cross_layout_morphing.geometry.sections import SectionedSurface
    from cross_layout_morphing.geometry.fairing import endpoint_preserving_faired_morph_points
    from cross_layout_morphing.geometry.twist import apply_endpoint_preserving_tip_twist
    from cross_layout_morphing.geometry.quality import assert_aircraft_quality, assert_aircraft_seams_closed
    from cross_layout_morphing.geometry.continuity import aircraft_seam_continuity_metrics
    from cross_layout_morphing.geometry.intersections import assert_no_aircraft_self_intersections
    from cross_layout_morphing.geometry.patch_intersections import assert_no_cross_patch_intersections
    from cross_layout_morphing.reference_cases import build_737_bwb_reference_pair, build_737_bwb_patch_seams
    from cross_layout_morphing.optimization.vlm import VLMFlightCondition, _rcaide_context, _build_solver_geometry
    from cross_layout_morphing.optimization.matched_lift import (
        solve_matched_lift, search_matched_lift_candidates, LiftTargetUnreachable,
    )

    v_a, v_b = (_load_vehicle("VnV.Vehicles.Boeing_737"), _load_vehicle("VnV.Vehicles.BWB"))
    for v in (v_a, v_b):
        for wing in v.wings:
            wing_planform(wing)
    a, b, metadata = build_737_bwb_reference_pair(
        v_a, v_b, n_span_centerbody=args.n_centerbody,
        n_span_outer_wing=args.n_outer_wing, n_curve=args.n_curve,
    )
    cg_a, cg_b = _cg(v_a), _cg(v_b)
    flight = VLMFlightCondition()
    Data, VLM, settings, conditions = _rcaide_context(flight)

    def design(alpha, twist):
        seams = build_737_bwb_patch_seams(a, b, alpha)
        raw = morph_aircraft_points(a, b, alpha)
        points = endpoint_preserving_faired_morph_points(
            a, b, seams, alpha, width=args.fairing_width
        )
        points = apply_endpoint_preserving_tip_twist(points, a, alpha, twist)
        candidate = AircraftGeometry({
            k: SurfacePatch(
                patch_id=k, role=p.role, parent_id=p.parent_id,
                surface=SectionedSurface(p.surface.span_eta, p.surface.curve_eta, points[k]),
            ) for k, p in a.patches.items()
        })
        diagnostics = {
            "maximum_displacement_m": max(
                float(np.max(np.linalg.norm(points[k]-raw[k], axis=-1))) for k in a.patch_ids
            ),
            "effective_tip_twist_deg": twist*16*alpha**2*(1-alpha)**2,
        }
        try:
            assert_aircraft_quality(candidate)
            assert_aircraft_seams_closed(candidate, seams)
            assert_no_aircraft_self_intersections(candidate)
            assert_no_cross_patch_intersections(candidate, seams=seams)
            continuity = aircraft_seam_continuity_metrics(candidate, seams)
            if any(m.degenerate_tangent_sample_count for m in continuity.values()):
                raise ValueError("Degenerate seam tangent basis.")
            angle = max(m.maximum_tangent_plane_angle_deg for m in continuity.values())
            diagnostics["maximum_tangent_plane_angle_deg"] = angle
            if angle > args.max_g1_angle:
                raise ValueError("G1 tangent-plane angle exceeds design limit.")
            if diagnostics["maximum_displacement_m"] > args.max_displacement:
                raise ValueError("Geometry displacement exceeds design limit.")
        except ValueError as error:
            return dict(diagnostics, feasible=False, reason=str(error))

        cg = (1-alpha)*cg_a + alpha*cg_b
        geometry, vd = _build_solver_geometry(Data, a, points, cg, np)
        def evaluate(angle):
            conditions.aerodynamics.angles.alpha = np.array([[np.deg2rad(angle)]])
            result = VLM(conditions, settings, geometry, VD=vd)
            return {
                "CLift": result.CLift[0, 0], "CDrag_induced": result.CDrag_induced[0, 0],
                "CM": result.CM[0, 0], "reference_area": geometry.reference_area,
            }
        try:
            matched = solve_matched_lift(evaluate, args.target_lift_area)
        except LiftTargetUnreachable as error:
            return dict(diagnostics, feasible=False, reason=str(error))
        return dict(diagnostics, feasible=True, panel_count=int(vd.n_cp), **asdict(matched))

    search = search_matched_lift_candidates(design, args.fractions, args.twists)
    best = search["best"]
    if best is None:
        raise RuntimeError("No feasible matched-lift candidate: " + json.dumps(search))
    # Rebuild and solve the selected design again rather than trusting a cached objective.
    verified = design(best["morph_fraction"], best["tip_twist_design_deg"])
    if not verified["feasible"] or not np.isclose(
        verified["induced_drag_area_m2"], best["induced_drag_area_m2"], rtol=1e-8, atol=1e-10
    ):
        raise RuntimeError("Selected design failed independent rebuild/re-solve.")
    print(json.dumps({
        "method": "deterministic sampled two-variable search with bracketed equal-lift solve",
        "target_lift_area_m2": args.target_lift_area,
        "mach": flight.mach,
        "velocity_m_s": flight.mach*flight.speed_of_sound_m_s,
        "constraints": {"maximum_g1_angle_deg": args.max_g1_angle,
                        "maximum_displacement_m": args.max_displacement,
                        "lift_tolerance_m2": 1e-3},
        "fairing_width": args.fairing_width,
        "reference_pair": asdict(metadata),
        "search": search,
        "reverified_best": verified,
        "scope": "Four camber patches, same L/q, induced drag only, no trim or mission model.",
    }, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
