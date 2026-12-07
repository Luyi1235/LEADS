"""Build the provisional 737-to-BWB canonical VLM patch pair.

Example:
    python scripts/prepare_737_bwb_morph_pair.py
    python scripts/prepare_737_bwb_morph_pair.py --body-cutoff-tag Fuel_Wall
    python scripts/prepare_737_bwb_morph_pair.py --scan-bwb-cutoffs

The output is a geometry/correspondence inventory, not a validated morph.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body-cutoff-tag", default="Cabin_Wall")
    parser.add_argument("--n-source-spanwise", type=int, default=48)
    parser.add_argument("--n-source-chordwise", type=int, default=12)
    parser.add_argument("--n-centerbody", type=int, default=16)
    parser.add_argument("--n-outer-wing", type=int, default=24)
    parser.add_argument("--n-curve", type=int, default=13)
    parser.add_argument("--uniform-spacing", action="store_true")
    parser.add_argument("--scan-bwb-cutoffs", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    upstream = root / "upstream" / "RCAIDE_LEADS"
    if not (upstream / "RCAIDE").is_dir():
        raise SystemExit(
            "RCAIDE submodule is missing. Run "
            "'git submodule update --init --recursive' from the repository root."
        )
    sys.path.insert(0, str(upstream))
    sys.path.insert(0, str(root))

    vehicle_737 = importlib.import_module(
        "VnV.Vehicles.Boeing_737"
    ).vehicle_setup()
    vehicle_bwb = importlib.import_module(
        "VnV.Vehicles.BWB"
    ).vehicle_setup()

    from RCAIDE.Library.Methods.Geometry.Planform.wing_planform import wing_planform
    for source_vehicle in (vehicle_737, vehicle_bwb):
        for source_wing in source_vehicle.wings:
            wing_planform(source_wing)

    from cross_layout_morphing.reference_cases import (
        build_737_bwb_reference_pair,
        build_737_bwb_seam_map,
        list_bwb_cutoff_candidates,
    )
    from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch
    from cross_layout_morphing.geometry.constraints import (
        seam_constrained_morph_points,
        seam_constraint_correction_metrics,
        morphed_aircraft_seam_penalty,
    )
    from cross_layout_morphing.geometry.quality import (
        PatchSeam,
        aircraft_quality_metrics,
        aircraft_seam_metrics,
        morphed_aircraft_quality_metrics,
        morphed_aircraft_seam_metrics,
    )
    from cross_layout_morphing.geometry.sections import SectionedSurface
    from cross_layout_morphing.geometry.aircraft import morph_aircraft_points
    from cross_layout_morphing.geometry.constraints import (
        project_aircraft_seam_tangents,
        seam_tangent_projection_metrics,
    )
    from cross_layout_morphing.geometry.tangents import (
        aircraft_seam_tangent_metrics,
        morphed_aircraft_seam_tangent_penalty,
        seam_tangent_penalty,
    )
    from cross_layout_morphing.geometry.intersections import aircraft_intersection_report

    aligned_737, aligned_bwb, metadata = build_737_bwb_reference_pair(
        vehicle_737,
        vehicle_bwb,
        bwb_body_cutoff_segment_tag=args.body_cutoff_tag,
        n_source_spanwise_panels=args.n_source_spanwise,
        n_source_chordwise_panels=args.n_source_chordwise,
        n_span_centerbody=args.n_centerbody,
        n_span_outer_wing=args.n_outer_wing,
        n_curve=args.n_curve,
        cosine_spacing=not args.uniform_spacing,
    )

    def inventory(geometry):
        result = []
        for patch_id in geometry.patch_ids:
            patch = geometry.patches[patch_id]
            points = patch.surface.points
            result.append({
                "patch_id": patch_id,
                "role": patch.role,
                "shape": list(points.shape),
                "minimum_xyz": np.min(points.reshape(-1, 3), axis=0).tolist(),
                "maximum_xyz": np.max(points.reshape(-1, 3), axis=0).tolist(),
            })
        return result

    seams_737 = build_737_bwb_seam_map(metadata, layout="737")
    seams_bwb = build_737_bwb_seam_map(metadata, layout="BWB")
    # Positional seam operations are independent of the transverse scale.
    seams = seams_737

    def geometry_with_points(reference, point_arrays, name):
        patches = {}
        for patch_id in reference.patch_ids:
            source = reference.patches[patch_id]
            patches[patch_id] = SurfacePatch(
                patch_id=patch_id,
                role=source.role,
                surface=SectionedSurface(
                    span_eta=source.surface.span_eta,
                    curve_eta=source.surface.curve_eta,
                    points=np.asarray(point_arrays[patch_id]),
                    name=f"{patch_id}_{name}",
                ),
                parent_id=source.parent_id,
            )
        return AircraftGeometry(patches, name=name)

    def intersection_summary(report):
        return {
            "intersection_count": report.intersection_count,
            "self_intersection_count": report.self_intersection_count,
            "cross_patch_intersection_count": report.cross_patch_intersection_count,
            "candidate_pair_count": report.candidate_pair_count,
            "tested_pair_count": report.tested_pair_count,
            "degenerate_triangle_count": report.degenerate_triangle_count,
            "sample_intersections": [
                asdict(item) for item in report.intersections[:10]
            ],
        }

    endpoint_tangent_quality = {
        "737": {
            seam_id: asdict(metrics)
            for seam_id, metrics in aircraft_seam_tangent_metrics(
                aligned_737,
                {key: seam for key, seam in seams_737.items() if seam.c1_required},
            ).items()
        },
        "BWB": {
            seam_id: asdict(metrics)
            for seam_id, metrics in aircraft_seam_tangent_metrics(
                aligned_bwb,
                {key: seam for key, seam in seams_bwb.items() if seam.c1_required},
            ).items()
        },
    }
    endpoint_intersection_quality = {
        "737": intersection_summary(
            aircraft_intersection_report(aligned_737, seams=seams_737)
        ),
        "BWB": intersection_summary(
            aircraft_intersection_report(aligned_bwb, seams=seams_bwb)
        ),
    }

    endpoint_corrections = {
        "737": {
            seam_id: asdict(metrics)
            for seam_id, metrics in seam_constraint_correction_metrics(
                aligned_737, seams
            ).items()
        },
        "BWB": {
            seam_id: asdict(metrics)
            for seam_id, metrics in seam_constraint_correction_metrics(
                aligned_bwb, seams
            ).items()
        },
    }

    endpoint_points = np.concatenate([
        patch.surface.points.reshape(-1, 3)
        for geometry in (aligned_737, aligned_bwb)
        for patch in geometry.patches.values()
    ], axis=0)
    characteristic_length = float(
        np.linalg.norm(np.ptp(endpoint_points, axis=0))
    )
    if not np.isfinite(characteristic_length) or characteristic_length <= 0.0:
        raise ValueError("The reference pair has an invalid characteristic length.")

    def camber_surface_area(surface):
        points = surface.points
        p00 = points[:-1, :-1, :]
        p10 = points[1:, :-1, :]
        p11 = points[1:, 1:, :]
        p01 = points[:-1, 1:, :]
        area_1 = np.linalg.norm(np.cross(p10 - p00, p11 - p00), axis=-1)
        area_2 = np.linalg.norm(np.cross(p11 - p00, p01 - p00), axis=-1)
        return float(0.5 * np.sum(area_1 + area_2))

    cutoff_candidate_scan = None
    if args.scan_bwb_cutoffs:
        cutoff_candidate_scan = []
        for candidate in list_bwb_cutoff_candidates(
            vehicle_bwb, wing_bwb_tag=metadata.wing_bwb_tag
        ):
            try:
                if candidate.segment_tag == metadata.bwb_body_cutoff_segment_tag:
                    candidate_geometry = aligned_bwb
                    candidate_metadata = metadata
                else:
                    _, candidate_geometry, candidate_metadata = (
                        build_737_bwb_reference_pair(
                            vehicle_737,
                            vehicle_bwb,
                            bwb_body_cutoff_segment_tag=candidate.segment_tag,
                            n_source_spanwise_panels=args.n_source_spanwise,
                            n_source_chordwise_panels=args.n_source_chordwise,
                            n_span_centerbody=args.n_centerbody,
                            n_span_outer_wing=args.n_outer_wing,
                            n_curve=args.n_curve,
                            cosine_spacing=not args.uniform_spacing,
                        )
                    )
                candidate_seams = build_737_bwb_seam_map(
                    candidate_metadata, layout="BWB"
                )
                required_seams = {
                    key: seam for key, seam in candidate_seams.items()
                    if seam.c1_required
                }
                tangent_report = aircraft_seam_tangent_metrics(
                    candidate_geometry, required_seams
                )
                seam_report = aircraft_seam_metrics(
                    candidate_geometry, candidate_seams
                )
                intersection_report = aircraft_intersection_report(
                    candidate_geometry, seams=candidate_seams
                )
                candidate_points = np.concatenate(
                    [
                        patch.surface.points.reshape(-1, 3)
                        for patch in candidate_geometry.patches.values()
                    ],
                    axis=0,
                )
                candidate_scale = float(
                    np.linalg.norm(np.ptp(candidate_points, axis=0))
                )
                candidate_penalty = float(seam_tangent_penalty(
                    {
                        patch_id: candidate_geometry.patches[patch_id].surface.points
                        for patch_id in candidate_geometry.patch_ids
                    },
                    candidate_geometry,
                    required_seams,
                    length_scale=candidate_scale,
                ))
                centerbody_area = sum(
                    camber_surface_area(candidate_geometry.patches[patch_id].surface)
                    for patch_id in candidate_geometry.patch_ids
                    if patch_id.startswith("centerbody:")
                )
                outer_wing_area = sum(
                    camber_surface_area(candidate_geometry.patches[patch_id].surface)
                    for patch_id in candidate_geometry.patch_ids
                    if patch_id.startswith("outer_wing:")
                )
                total_camber_area = centerbody_area + outer_wing_area
                cutoff_candidate_scan.append({
                    "segment_tag": candidate.segment_tag,
                    "eta": candidate.eta,
                    "maximum_relative_tangent_mismatch": max(
                        item.maximum_relative_mismatch
                        for item in tangent_report.values()
                    ),
                    "maximum_tangent_angle_error_degrees": max(
                        item.maximum_tangent_angle_error_degrees
                        for item in tangent_report.values()
                    ),
                    "c1_compatible": all(
                        item.is_c1_compatible for item in tangent_report.values()
                    ),
                    "nondimensional_c1_penalty": candidate_penalty,
                    "centerbody_camber_area_fraction": (
                        centerbody_area / total_camber_area
                        if total_camber_area > 0.0 else 0.0
                    ),
                    "outer_wing_camber_area_fraction": (
                        outer_wing_area / total_camber_area
                        if total_camber_area > 0.0 else 0.0
                    ),
                    "maximum_seam_gap": max(
                        item.maximum_gap for item in seam_report.values()
                    ),
                    "intersection_count": intersection_report.intersection_count,
                    "degenerate_triangle_count": (
                        intersection_report.degenerate_triangle_count
                    ),
                })
            except Exception as exc:
                cutoff_candidate_scan.append({
                    "segment_tag": candidate.segment_tag,
                    "eta": candidate.eta,
                    "error": f"{type(exc).__name__}: {exc}",
                })
        cutoff_candidate_scan.sort(
            key=lambda item: item.get(
                "maximum_relative_tangent_mismatch", float("inf")
            )
        )

    morph_quality = []
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        patch_metrics = morphed_aircraft_quality_metrics(
            aligned_737, aligned_bwb, alpha
        )
        seam_metrics = morphed_aircraft_seam_metrics(
            aligned_737, aligned_bwb, seams, alpha
        )
        seam_penalty = morphed_aircraft_seam_penalty(
            aligned_737,
            aligned_bwb,
            seams,
            alpha,
            length_scale=characteristic_length,
        )
        seams_alpha = build_737_bwb_seam_map(
            metadata, layout="morph", alpha=alpha
        )
        unconstrained_points = morph_aircraft_points(
            aligned_737, aligned_bwb, alpha
        )
        unconstrained_geometry = geometry_with_points(
            aligned_737, unconstrained_points, f"unconstrained_alpha_{alpha:g}"
        )
        tangent_metrics = aircraft_seam_tangent_metrics(
            unconstrained_geometry,
            {key: seam for key, seam in seams_alpha.items() if seam.c1_required},
        )
        tangent_penalty = float(morphed_aircraft_seam_tangent_penalty(
            aligned_737,
            aligned_bwb,
            seams_alpha,
            alpha,
            length_scale=characteristic_length,
        ))
        intersection_metrics = aircraft_intersection_report(
            unconstrained_geometry, seams=seams_alpha
        )
        projected_points = project_aircraft_seam_tangents(
            unconstrained_points, aligned_737, seams_alpha
        )
        projected_geometry = geometry_with_points(
            aligned_737, projected_points, f"c1_projected_alpha_{alpha:g}"
        )
        projection_metrics = seam_tangent_projection_metrics(
            unconstrained_points,
            projected_points,
            aligned_737,
            seams_alpha,
        )
        projected_tangent_metrics = aircraft_seam_tangent_metrics(
            projected_geometry,
            {key: seam for key, seam in seams_alpha.items() if seam.c1_required},
        )
        projected_seam_metrics = aircraft_seam_metrics(
            projected_geometry, seams_alpha
        )
        projected_intersection_metrics = aircraft_intersection_report(
            projected_geometry, seams=seams_alpha
        )
        constrained_points = seam_constrained_morph_points(
            aligned_737, aligned_bwb, seams, alpha
        )
        constrained_geometry = geometry_with_points(
            aligned_737, constrained_points, f"constrained_alpha_{alpha:g}"
        )
        constrained_seam_metrics = aircraft_seam_metrics(
            constrained_geometry, seams
        )
        constrained_patch_metrics = aircraft_quality_metrics(
            constrained_geometry
        )
        morph_quality.append({
            "alpha": alpha,
            "unconstrained_seam_penalty": float(seam_penalty),
            "unconstrained_patch_quality": {
                patch_id: asdict(metrics)
                for patch_id, metrics in patch_metrics.items()
            },
            "unconstrained_seam_quality": {
                seam_id: asdict(metrics)
                for seam_id, metrics in seam_metrics.items()
            },
            "seam_tangent_quality": {
                seam_id: asdict(metrics)
                for seam_id, metrics in tangent_metrics.items()
            },
            "unconstrained_seam_tangent_penalty": tangent_penalty,
            "intersection_quality": intersection_summary(intersection_metrics),
            "c1_projection_quality": {
                seam_id: asdict(metrics)
                for seam_id, metrics in projection_metrics.items()
            },
            "projected_seam_tangent_quality": {
                seam_id: asdict(metrics)
                for seam_id, metrics in projected_tangent_metrics.items()
            },
            "projected_maximum_seam_gap": max(
                metrics.maximum_gap
                for metrics in projected_seam_metrics.values()
            ),
            "projected_intersection_quality": intersection_summary(
                projected_intersection_metrics
            ),
            "constrained_patch_quality": {
                patch_id: asdict(metrics)
                for patch_id, metrics in constrained_patch_metrics.items()
            },
            "constrained_seam_quality": {
                seam_id: asdict(metrics)
                for seam_id, metrics in constrained_seam_metrics.items()
            },
        })

    print(json.dumps({
        "metadata": asdict(metadata),
        "layout_737": inventory(aligned_737),
        "layout_bwb": inventory(aligned_bwb),
        "endpoint_seam_corrections": endpoint_corrections,
        "endpoint_seam_tangent_quality": endpoint_tangent_quality,
        "endpoint_intersection_quality": endpoint_intersection_quality,
        "bwb_cutoff_candidate_scan": cutoff_candidate_scan,
        "morph_quality": morph_quality,
        "scope": (
            "Wing/centerbody VLM camber-surface morph. The separate 737 fuselage "
            "VLM lifting plane is excluded from the canonical morph patch set."
        ),
        "warning": (
            "The selected VLM patch edges are checked by the reported seam "
            "metrics. Triangle intersection screening is included in this report, "
            "but full-thickness OML continuity, watertightness and aerodynamic "
            "equivalence have not been validated."
        ),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
