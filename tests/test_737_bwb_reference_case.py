from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest

import cross_layout_morphing.reference_cases.boeing_737_to_bwb as reference_case
from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch
from cross_layout_morphing.geometry.sections import SectionedSurface, slice_sectioned_surface


def make_surface(offset=0.0, mirror_y=False):
    span = np.linspace(0.0, 1.0, 6)
    curve = np.linspace(0.0, 1.0, 7)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")
    y_mesh = -span_mesh if mirror_y else span_mesh
    points = np.stack(
        (
            span_mesh + curve_mesh + offset,
            y_mesh,
            curve_mesh,
        ),
        axis=-1,
    )
    return SectionedSurface(span, curve, points)


def make_vehicle_geometry_737():
    return AircraftGeometry(
        {
            "fuselage:fuselage:positive": SurfacePatch(
                "fuselage:fuselage:positive", "fuselage_vlm_surface", make_surface()
            ),
            "fuselage:fuselage:negative": SurfacePatch(
                "fuselage:fuselage:negative", "fuselage_vlm_surface", make_surface(mirror_y=True)
            ),
            "wing:main_wing:positive": SurfacePatch(
                "wing:main_wing:positive", "wing", make_surface(1.0)
            ),
            "wing:main_wing:negative": SurfacePatch(
                "wing:main_wing:negative", "wing", make_surface(1.0, mirror_y=True)
            ),
        },
        name="737",
    )


def make_vehicle_geometry_bwb():
    patches = {}
    for side in ("positive", "negative"):
        full_surface = make_surface(2.0, mirror_y=(side == "negative"))
        centerbody = slice_sectioned_surface(full_surface, 0.0, 0.224933)
        outer_wing = slice_sectioned_surface(full_surface, 0.224933, 1.0)
        center_id = f"bwb_centerbody:main_wing:{side}"
        outer_id = f"bwb_outer_wing:main_wing:{side}"
        patches[center_id] = SurfacePatch(center_id, "centerbody", centerbody)
        patches[outer_id] = SurfacePatch(outer_id, "wing", outer_wing)
    return AircraftGeometry(patches, name="BWB")


def make_reference_components():
    fuselage = SimpleNamespace(tag="fuselage", width=3.76)
    wing_737 = SimpleNamespace(
        tag="main_wing",
        xz_plane_symmetric=True,
        spans=SimpleNamespace(projected=35.8),
    )
    cabin_wall = SimpleNamespace(tag="Cabin_Wall", percent_span_location=0.224933)
    fuel_wall = SimpleNamespace(tag="Fuel_Wall", percent_span_location=0.2513)
    wing_bwb = SimpleNamespace(
        tag="main_wing",
        xz_plane_symmetric=True,
        spans=SimpleNamespace(projected=48.37),
        segments=OrderedDict(
            (("Cabin_Wall", cabin_wall), ("Fuel_Wall", fuel_wall))
        ),
    )
    vehicle_737 = SimpleNamespace(
        tag="B737",
        wings=[wing_737],
        fuselages=[fuselage],
    )
    vehicle_bwb = SimpleNamespace(
        tag="BWB",
        wings=[wing_bwb],
        fuselages=[],
    )
    return vehicle_737, vehicle_bwb, fuselage, wing_737, wing_bwb


def test_reference_cutoffs_derive_from_fuselage_width_and_bwb_segment():
    _, _, fuselage, wing_737, wing_bwb = make_reference_components()
    eta_737, eta_bwb = reference_case.derive_737_bwb_span_cutoffs(
        fuselage,
        wing_737,
        wing_bwb,
        bwb_body_cutoff_segment_tag="Cabin_Wall",
    )
    assert eta_737 == pytest.approx(3.76 / 35.8)
    assert eta_bwb == pytest.approx(0.224933)


def test_reference_pair_builder_returns_four_canonical_half_aircraft_patches(monkeypatch):
    vehicle_737, vehicle_bwb, _, _, _ = make_reference_components()
    geometries = {
        "B737": make_vehicle_geometry_737(),
        "BWB": make_vehicle_geometry_bwb(),
    }
    importer_calls = []

    def fake_vehicle_import(vehicle, *args, **kwargs):
        importer_calls.append((vehicle.tag, kwargs))
        return geometries[vehicle.tag]

    monkeypatch.setattr(
        reference_case,
        "rcaide_vehicle_to_vlm_geometry",
        fake_vehicle_import,
    )

    aligned_737, aligned_bwb, metadata = reference_case.build_737_bwb_reference_pair(
        vehicle_737,
        vehicle_bwb,
        n_source_spanwise_panels=8,
        n_source_chordwise_panels=6,
        n_span_centerbody=5,
        n_span_outer_wing=7,
        n_curve=6,
    )

    bwb_import_kwargs = next(kwargs for tag, kwargs in importer_calls if tag == "BWB")
    assert bwb_import_kwargs["split_bwb_vlm_surfaces"] is True
    assert bwb_import_kwargs["bwb_body_cutoff_segment_tag"] == "cabin_wall"

    assert aligned_737.patch_ids == (
        "centerbody:negative",
        "centerbody:positive",
        "outer_wing:negative",
        "outer_wing:positive",
    )
    assert aligned_bwb.patch_ids == aligned_737.patch_ids
    assert metadata.eta_737_wing_cutoff == pytest.approx(3.76 / 35.8)
    assert metadata.eta_bwb_body_cutoff == pytest.approx(0.224933)
    assert aligned_737.patches["centerbody:positive"].surface.points.shape == (5, 6, 3)
    assert aligned_bwb.patches["outer_wing:negative"].surface.points.shape == (7, 6, 3)


def test_reference_cutoff_rejects_missing_bwb_segment_and_non_symmetric_wings():
    _, _, fuselage, wing_737, wing_bwb = make_reference_components()
    with pytest.raises(ValueError, match="exactly one BWB wing segment"):
        reference_case.derive_737_bwb_span_cutoffs(
            fuselage,
            wing_737,
            wing_bwb,
            bwb_body_cutoff_segment_tag="missing",
        )

    wing_737.xz_plane_symmetric = False
    with pytest.raises(ValueError, match="must be xz-plane symmetric"):
        reference_case.derive_737_bwb_span_cutoffs(
            fuselage,
            wing_737,
            wing_bwb,
        )



def test_reference_pair_uses_contiguous_737_wing_regions_and_keeps_both_endpoint_seams_closed(monkeypatch):
    from cross_layout_morphing.geometry.quality import (
        PatchSeam,
        aircraft_seam_metrics,
        morphed_aircraft_seam_metrics,
    )
    from cross_layout_morphing.geometry.constraints import (
        seam_constrained_morph_points,
        seam_constraint_correction_metrics,
    )

    vehicle_737, vehicle_bwb, _, _, _ = make_reference_components()
    geometries = {
        "B737": make_vehicle_geometry_737(),
        "BWB": make_vehicle_geometry_bwb(),
    }
    monkeypatch.setattr(
        reference_case,
        "rcaide_vehicle_to_vlm_geometry",
        lambda vehicle, *args, **kwargs: geometries[vehicle.tag],
    )
    aligned_737, aligned_bwb, metadata = reference_case.build_737_bwb_reference_pair(
        vehicle_737,
        vehicle_bwb,
        n_source_spanwise_panels=8,
        n_source_chordwise_panels=6,
        n_span_centerbody=5,
        n_span_outer_wing=7,
        n_curve=6,
    )
    seams = {
        f"joint_{side}": PatchSeam(
            f"joint_{side}",
            f"centerbody:{side}",
            "span_end",
            f"outer_wing:{side}",
            "span_start",
        )
        for side in ("positive", "negative")
    }

    for side in ("positive", "negative"):
        center = aligned_737.patches[f"centerbody:{side}"].surface
        outer = aligned_737.patches[f"outer_wing:{side}"].surface
        np.testing.assert_allclose(
            center.points[-1], outer.points[0], rtol=0.0, atol=1.0e-14
        )

    for geometry in (aligned_737, aligned_bwb):
        report = aircraft_seam_metrics(geometry, seams)
        assert all(metrics.is_closed for metrics in report.values())
        assert all(metrics.maximum_gap == pytest.approx(0.0, abs=1.0e-14)
                   for metrics in report.values())

    for geometry in (aligned_737, aligned_bwb):
        corrections = seam_constraint_correction_metrics(geometry, seams)
        assert all(metrics.maximum_point_correction == pytest.approx(0.0)
                   for metrics in corrections.values())

    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        points = seam_constrained_morph_points(
            aligned_737, aligned_bwb, seams, alpha
        )
        for side in ("positive", "negative"):
            np.testing.assert_allclose(
                points[f"centerbody:{side}"][-1],
                points[f"outer_wing:{side}"][0],
                rtol=0.0,
                atol=1.0e-14,
            )
        report = morphed_aircraft_seam_metrics(
            aligned_737, aligned_bwb, seams, alpha
        )
        assert all(metrics.maximum_gap == pytest.approx(0.0, abs=1.0e-14)
                   for metrics in report.values())

    assert metadata.eta_737_wing_cutoff == pytest.approx(3.76 / 35.8)


def test_reference_pair_has_scale_aware_c1_reports_at_both_endpoints(monkeypatch):
    from cross_layout_morphing.geometry.tangents import (
        aircraft_seam_tangent_metrics,
    )
    from cross_layout_morphing.reference_cases import build_737_bwb_seam_map

    vehicle_737, vehicle_bwb, _, _, _ = make_reference_components()
    geometries = {
        "B737": make_vehicle_geometry_737(),
        "BWB": make_vehicle_geometry_bwb(),
    }
    monkeypatch.setattr(
        reference_case,
        "rcaide_vehicle_to_vlm_geometry",
        lambda vehicle, *args, **kwargs: geometries[vehicle.tag],
    )
    aligned_737, aligned_bwb, metadata = reference_case.build_737_bwb_reference_pair(
        vehicle_737,
        vehicle_bwb,
        n_source_spanwise_panels=8,
        n_source_chordwise_panels=6,
        n_span_centerbody=5,
        n_span_outer_wing=7,
        n_curve=6,
    )

    all_seams_737 = build_737_bwb_seam_map(metadata, layout="737")
    all_seams_bwb = build_737_bwb_seam_map(metadata, layout="BWB")
    seams_737 = {
        seam_id: seam for seam_id, seam in all_seams_737.items()
        if seam.c1_required
    }
    seams_bwb = {
        seam_id: seam for seam_id, seam in all_seams_bwb.items()
        if seam.c1_required
    }
    report_737 = aircraft_seam_tangent_metrics(aligned_737, seams_737)
    report_bwb = aircraft_seam_tangent_metrics(aligned_bwb, seams_bwb)

    assert all(metrics.is_c1_compatible for metrics in report_737.values())
    assert all(metrics.is_c1_compatible for metrics in report_bwb.values())
    assert all(
        metrics.maximum_derivative_mismatch == pytest.approx(0.0, abs=1.0e-12)
        for metrics in (*report_737.values(), *report_bwb.values())
    )

    alpha = 0.5
    seams_morph = build_737_bwb_seam_map(
        metadata, layout="morph", alpha=alpha
    )
    eta_morph = (
        (1.0 - alpha) * metadata.eta_737_wing_cutoff
        + alpha * metadata.eta_bwb_body_cutoff
    )
    assert seams_morph["centerbody_outer_wing_positive"].transverse_scale_a == pytest.approx(
        1.0 / eta_morph
    )
    assert seams_morph["centerbody_outer_wing_positive"].transverse_scale_b == pytest.approx(
        1.0 / (1.0 - eta_morph)
    )
    assert seams_morph["centerbody_symmetry"].c1_required is False

    from cross_layout_morphing.geometry.intersections import (
        aircraft_intersection_report,
    )
    intersection_report = aircraft_intersection_report(
        aligned_737, seams=all_seams_737
    )
    assert not intersection_report.has_intersections


def test_reference_pair_seam_map_rejects_invalid_layout_or_alpha():
    from cross_layout_morphing.reference_cases import build_737_bwb_seam_map

    vehicle_737, vehicle_bwb, _, _, _ = make_reference_components()
    geometries = {
        "B737": make_vehicle_geometry_737(),
        "BWB": make_vehicle_geometry_bwb(),
    }
    original_importer = reference_case.rcaide_vehicle_to_vlm_geometry
    reference_case.rcaide_vehicle_to_vlm_geometry = (
        lambda vehicle, *args, **kwargs: geometries[vehicle.tag]
    )
    try:
        _, _, metadata = reference_case.build_737_bwb_reference_pair(
            vehicle_737, vehicle_bwb
        )
    finally:
        reference_case.rcaide_vehicle_to_vlm_geometry = original_importer

    with pytest.raises(ValueError, match="layout must be"):
        build_737_bwb_seam_map(metadata, layout="unknown")
    with pytest.raises(ValueError, match="alpha must"):
        build_737_bwb_seam_map(metadata, layout="morph", alpha=1.5)


def test_bwb_cutoff_candidate_discovery_is_sorted_and_normalized():
    from cross_layout_morphing.reference_cases import list_bwb_cutoff_candidates

    _, vehicle_bwb, _, _, _ = make_reference_components()
    candidates = list_bwb_cutoff_candidates(vehicle_bwb)
    assert [item.segment_tag for item in candidates] == [
        "cabin_wall",
        "fuel_wall",
    ]
    assert [item.eta for item in candidates] == pytest.approx([
        0.224933,
        0.2513,
    ])


def test_737_bwb_dynamic_seam_scales_match_reference_cutoffs():
    from cross_layout_morphing.reference_cases import (
        build_737_bwb_seam_map,
        build_737_bwb_seam_scales,
    )

    vehicle_737, vehicle_bwb, _, _, _ = make_reference_components()
    geometries = {
        "B737": make_vehicle_geometry_737(),
        "BWB": make_vehicle_geometry_bwb(),
    }
    original_importer = reference_case.rcaide_vehicle_to_vlm_geometry
    reference_case.rcaide_vehicle_to_vlm_geometry = (
        lambda vehicle, *args, **kwargs: geometries[vehicle.tag]
    )
    try:
        _, _, metadata = reference_case.build_737_bwb_reference_pair(
            vehicle_737, vehicle_bwb
        )
    finally:
        reference_case.rcaide_vehicle_to_vlm_geometry = original_importer

    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        dynamic = build_737_bwb_seam_scales(metadata, alpha)
        static = build_737_bwb_seam_map(
            metadata, layout="morph", alpha=alpha
        )
        for side in ("positive", "negative"):
            seam_id = f"centerbody_outer_wing_{side}"
            assert dynamic[seam_id][0] == pytest.approx(
                static[seam_id].transverse_scale_a
            )
            assert dynamic[seam_id][1] == pytest.approx(
                static[seam_id].transverse_scale_b
            )
