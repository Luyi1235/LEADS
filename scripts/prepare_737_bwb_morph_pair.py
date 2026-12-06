"""Build the provisional 737-to-BWB canonical VLM patch pair.

Example:
    python scripts/prepare_737_bwb_morph_pair.py
    python scripts/prepare_737_bwb_morph_pair.py --body-cutoff-tag Fuel_Wall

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

    from cross_layout_morphing.reference_cases import build_737_bwb_reference_pair
    from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch
    from cross_layout_morphing.geometry.intersections import (
        aircraft_self_intersection_metrics,
        morphed_aircraft_self_intersection_metrics,
    )
    from cross_layout_morphing.geometry.continuity import (
        aircraft_seam_continuity_metrics,
        constrain_aircraft_seam_tangents,
        morphed_aircraft_seam_continuity_metrics,
    )
    from cross_layout_morphing.geometry.patch_intersections import (
        aircraft_cross_patch_intersection_metrics,
        morphed_aircraft_cross_patch_intersection_metrics,
    )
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

    def transverse_scale(geometry, patch_id, edge):
        surface = geometry.patches[patch_id].surface
        if edge.startswith("span_"):
            vectors = surface.points[-1, :, :] - surface.points[0, :, :]
        else:
            vectors = surface.points[:, -1, :] - surface.points[:, 0, :]
        return float(np.mean(np.linalg.norm(vectors, axis=-1)))

    def make_seams(alpha=None):
        seams_at_alpha = {}
        for side in ("positive", "negative"):
            patch_a = f"centerbody:{side}"
            patch_b = f"outer_wing:{side}"
            scale_a_737 = transverse_scale(aligned_737, patch_a, "span_end")
            scale_b_737 = transverse_scale(aligned_737, patch_b, "span_start")
            scale_a_bwb = transverse_scale(aligned_bwb, patch_a, "span_end")
            scale_b_bwb = transverse_scale(aligned_bwb, patch_b, "span_start")
            if alpha is None:
                scale_a = scale_a_737
                scale_b = scale_b_737
            else:
                scale_a = (1.0 - alpha) * scale_a_737 + alpha * scale_a_bwb
                scale_b = (1.0 - alpha) * scale_b_737 + alpha * scale_b_bwb
            seam_id = f"centerbody_outer_wing_{side}"
            seams_at_alpha[seam_id] = PatchSeam(
                seam_id=seam_id,
                patch_a=patch_a,
                edge_a="span_end",
                patch_b=patch_b,
                edge_b="span_start",
                transverse_scale_a=scale_a,
                transverse_scale_b=scale_b,
            )

        # The positive/negative half-wing camber surfaces share their root
        # edge on the aircraft symmetry plane. Declare this topology seam so
        # its legitimate contact is not misclassified as a cross-patch clash.
        negative_id = "centerbody:negative"
        positive_id = "centerbody:positive"
        negative_scale_737 = transverse_scale(aligned_737, negative_id, "span_start")
        positive_scale_737 = transverse_scale(aligned_737, positive_id, "span_start")
        negative_scale_bwb = transverse_scale(aligned_bwb, negative_id, "span_start")
        positive_scale_bwb = transverse_scale(aligned_bwb, positive_id, "span_start")
        if alpha is None:
            negative_scale = negative_scale_737
            positive_scale = positive_scale_737
        else:
            negative_scale = (
                (1.0 - alpha) * negative_scale_737 + alpha * negative_scale_bwb
            )
            positive_scale = (
                (1.0 - alpha) * positive_scale_737 + alpha * positive_scale_bwb
            )
        seams_at_alpha["centerbody_symmetry"] = PatchSeam(
            seam_id="centerbody_symmetry",
            patch_a=negative_id,
            edge_a="span_start",
            patch_b=positive_id,
            edge_b="span_start",
            c1_required=False,
            transverse_scale_a=negative_scale,
            transverse_scale_b=positive_scale,
        )
        return seams_at_alpha

    seams_737 = make_seams()
    seams_bwb = {
        seam_id: PatchSeam(
            seam_id=seam.seam_id,
            patch_a=seam.patch_a,
            edge_a=seam.edge_a,
            patch_b=seam.patch_b,
            edge_b=seam.edge_b,
            reverse_b=seam.reverse_b,
            c1_required=seam.c1_required,
            transverse_scale_a=transverse_scale(aligned_bwb, seam.patch_a, seam.edge_a),
            transverse_scale_b=transverse_scale(aligned_bwb, seam.patch_b, seam.edge_b),
        )
        for seam_id, seam in seams_737.items()
    }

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

    endpoint_corrections = {
        "737": {
            seam_id: asdict(metrics)
            for seam_id, metrics in seam_constraint_correction_metrics(
                aligned_737, seams_737
            ).items()
        },
        "BWB": {
            seam_id: asdict(metrics)
            for seam_id, metrics in seam_constraint_correction_metrics(
                aligned_bwb, seams_bwb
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

    morph_quality = []
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        alpha_seams = make_seams(alpha)
        patch_metrics = morphed_aircraft_quality_metrics(
            aligned_737, aligned_bwb, alpha
        )
        seam_metrics = morphed_aircraft_seam_metrics(
            aligned_737, aligned_bwb, alpha_seams, alpha
        )
        unconstrained_intersections = morphed_aircraft_self_intersection_metrics(
            aligned_737, aligned_bwb, alpha
        )
        seam_penalty = morphed_aircraft_seam_penalty(
            aligned_737,
            aligned_bwb,
            seams_737,
            alpha,
            length_scale=characteristic_length,
        )
        constrained_points = seam_constrained_morph_points(
            aligned_737, aligned_bwb, alpha_seams, alpha
        )
        constrained_geometry = geometry_with_points(
            aligned_737, constrained_points, f"constrained_alpha_{alpha:g}"
        )
        constrained_seam_metrics = aircraft_seam_metrics(
            constrained_geometry, alpha_seams
        )
        unconstrained_c1_metrics = morphed_aircraft_seam_continuity_metrics(
            aligned_737, aligned_bwb, alpha_seams, alpha
        )
        constrained_c1_metrics = aircraft_seam_continuity_metrics(
            constrained_geometry, alpha_seams
        )
        unconstrained_cross_patch_metrics = (
            morphed_aircraft_cross_patch_intersection_metrics(
                aligned_737, aligned_bwb, alpha, seams=alpha_seams
            )
        )
        constrained_cross_patch_metrics = (
            aircraft_cross_patch_intersection_metrics(
                constrained_geometry, seams=alpha_seams
            )
        )
        constrained_patch_metrics = aircraft_quality_metrics(
            constrained_geometry
        )
        constrained_intersections = aircraft_self_intersection_metrics(
            constrained_geometry
        )
        c1_constrained_points = constrain_aircraft_seam_tangents(
            constrained_points, aligned_737, alpha_seams
        )
        c1_constrained_geometry = geometry_with_points(
            aligned_737,
            c1_constrained_points,
            f"c1_constrained_alpha_{alpha:g}",
        )
        c1_constrained_patch_metrics = aircraft_quality_metrics(
            c1_constrained_geometry
        )
        c1_constrained_intersections = aircraft_self_intersection_metrics(
            c1_constrained_geometry
        )
        c1_constrained_seam_metrics = aircraft_seam_metrics(
            c1_constrained_geometry, alpha_seams
        )
        c1_constrained_c1_metrics = aircraft_seam_continuity_metrics(
            c1_constrained_geometry, alpha_seams
        )
        c1_constrained_cross_patch_metrics = (
            aircraft_cross_patch_intersection_metrics(
                c1_constrained_geometry, seams=alpha_seams
            )
        )
        maximum_tangent_correction = max(
            float(np.max(np.linalg.norm(
                np.asarray(c1_constrained_points[patch_id])
                - np.asarray(constrained_points[patch_id]),
                axis=-1,
            )))
            for patch_id in aligned_737.patch_ids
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
            "unconstrained_self_intersections": {
                patch_id: asdict(metrics)
                for patch_id, metrics in unconstrained_intersections.items()
            },
            "constrained_patch_quality": {
                patch_id: asdict(metrics)
                for patch_id, metrics in constrained_patch_metrics.items()
            },
            "constrained_seam_quality": {
                seam_id: asdict(metrics)
                for seam_id, metrics in constrained_seam_metrics.items()
            },
            "constrained_self_intersections": {
                patch_id: asdict(metrics)
                for patch_id, metrics in constrained_intersections.items()
            },
            "unconstrained_c1_continuity": {
                seam_id: asdict(metrics)
                for seam_id, metrics in unconstrained_c1_metrics.items()
            },
            "constrained_c1_continuity": {
                seam_id: asdict(metrics)
                for seam_id, metrics in constrained_c1_metrics.items()
            },
            "unconstrained_cross_patch_intersections": {
                f"{pair[0]}|{pair[1]}": asdict(metrics)
                for pair, metrics in unconstrained_cross_patch_metrics.items()
            },
            "constrained_cross_patch_intersections": {
                f"{pair[0]}|{pair[1]}": asdict(metrics)
                for pair, metrics in constrained_cross_patch_metrics.items()
            },
            "c1_tangent_projection_maximum_point_correction": maximum_tangent_correction,
            "c1_constrained_patch_quality": {
                patch_id: asdict(metrics)
                for patch_id, metrics in c1_constrained_patch_metrics.items()
            },
            "c1_constrained_self_intersections": {
                patch_id: asdict(metrics)
                for patch_id, metrics in c1_constrained_intersections.items()
            },
            "c1_constrained_seam_quality": {
                seam_id: asdict(metrics)
                for seam_id, metrics in c1_constrained_seam_metrics.items()
            },
            "c1_constrained_c1_continuity": {
                seam_id: asdict(metrics)
                for seam_id, metrics in c1_constrained_c1_metrics.items()
            },
            "c1_constrained_cross_patch_intersections": {
                f"{pair[0]}|{pair[1]}": asdict(metrics)
                for pair, metrics in c1_constrained_cross_patch_metrics.items()
            },
        })

    print(json.dumps({
        "metadata": asdict(metadata),
        "layout_737": inventory(aligned_737),
        "layout_bwb": inventory(aligned_bwb),
        "endpoint_seam_corrections": endpoint_corrections,
        "morph_quality": morph_quality,
        "scope": (
            "Wing/centerbody VLM camber-surface morph. The separate 737 fuselage "
            "VLM lifting plane is excluded from the canonical morph patch set."
        ),
        "warning": (
            "C1 tangent projection is an exploratory geometry correction; "
            "its displacement, patch quality, self-intersections, seam metrics "
            "and cross-patch intersections are reported separately. It is not "
            "automatically accepted as physically valid. Full-thickness OML "
            "continuity and aerodynamic equivalence have not been validated."
        ),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
