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



def assert_geometry_gates(
    label,
    patch_quality,
    self_intersections,
    seam_quality,
    cross_patch_intersections,
    *,
    c1_metrics=None,
):
    """Fail native CI if a sampled candidate violates geometric invariants."""
    invalid_quality = [
        patch_id for patch_id, metrics in patch_quality.items()
        if not metrics.is_valid
    ]
    invalid_self = [
        patch_id for patch_id, metrics in self_intersections.items()
        if metrics.is_self_intersecting
    ]
    open_seams = [
        seam_id for seam_id, metrics in seam_quality.items()
        if not metrics.is_closed
    ]
    cross_patch = [
        pair for pair, metrics in cross_patch_intersections.items()
        if metrics.is_intersecting
    ]
    invalid_c1 = []
    if c1_metrics is not None:
        invalid_c1 = [
            seam_id for seam_id, metrics in c1_metrics.items()
            if not metrics.is_c0 or not metrics.is_c1 or not metrics.is_g1
            or metrics.degenerate_tangent_sample_count > 0
        ]
    failures = []
    if invalid_quality:
        failures.append(f"invalid patches={invalid_quality}")
    if invalid_self:
        failures.append(f"self-intersecting patches={invalid_self}")
    if open_seams:
        failures.append(f"open seams={open_seams}")
    if cross_patch:
        failures.append(f"cross-patch intersections={cross_patch}")
    if invalid_c1:
        failures.append(f"C0/C1/G1 continuity failures={invalid_c1}")
    if failures:
        raise RuntimeError(
            f"Geometry regression gate failed for {label}: " + "; ".join(failures)
        )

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

    from cross_layout_morphing.reference_cases import (
        build_737_bwb_patch_seams,
        build_737_bwb_reference_pair,
    )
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

    seams_737 = build_737_bwb_patch_seams(
        aligned_737, aligned_bwb, 0.0
    )
    seams_bwb = build_737_bwb_patch_seams(
        aligned_737, aligned_bwb, 1.0
    )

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
        alpha_seams = build_737_bwb_patch_seams(
            aligned_737, aligned_bwb, alpha
        )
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

        assert_geometry_gates(
            f"linear morph alpha={alpha:g}",
            unconstrained_patch_metrics,
            unconstrained_intersections,
            seam_metrics,
            unconstrained_cross_patch_metrics,
        )
        assert_geometry_gates(
            f"C0-projected morph alpha={alpha:g}",
            constrained_patch_metrics,
            constrained_intersections,
            constrained_seam_metrics,
            constrained_cross_patch_metrics,
        )
        assert_geometry_gates(
            f"C1-projected morph alpha={alpha:g}",
            c1_constrained_patch_metrics,
            c1_constrained_intersections,
            c1_constrained_seam_metrics,
            c1_constrained_cross_patch_metrics,
            c1_metrics=c1_constrained_c1_metrics,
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
