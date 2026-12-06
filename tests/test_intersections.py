import numpy as np
import pytest

from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch
from cross_layout_morphing.geometry.intersections import (
    aircraft_intersection_report,
    morphed_aircraft_intersection_report,
)
from cross_layout_morphing.geometry.quality import PatchSeam
from cross_layout_morphing.geometry.sections import SectionedSurface


def make_surface(points, name="surface"):
    return SectionedSurface(
        span_eta=np.linspace(0.0, 1.0, points.shape[0]),
        curve_eta=np.linspace(0.0, 1.0, points.shape[1]),
        points=points,
        name=name,
    )


def make_plane_xy(x0=0.0, x1=1.0, y0=0.0, y1=1.0, z=0.0):
    span, curve = np.meshgrid(
        np.linspace(x0, x1, 2),
        np.linspace(y0, y1, 2),
        indexing="ij",
    )
    return np.stack((span, curve, np.full_like(span, z)), axis=-1)


def make_aircraft(**patches):
    return AircraftGeometry({
        patch_id: SurfacePatch(
            patch_id, "test_surface", make_surface(points, patch_id)
        )
        for patch_id, points in patches.items()
    })


def test_disjoint_parallel_patches_have_no_intersections():
    aircraft = make_aircraft(
        lower=make_plane_xy(z=0.0),
        upper=make_plane_xy(z=2.0),
    )
    report = aircraft_intersection_report(aircraft)
    assert not report.has_intersections
    assert report.intersection_count == 0
    assert report.candidate_pair_count >= 0


def test_transverse_cross_patch_intersection_is_detected():
    plane_xy = make_plane_xy()
    span, curve = np.meshgrid(
        np.linspace(0.0, 1.0, 2),
        np.linspace(-0.5, 0.5, 2),
        indexing="ij",
    )
    plane_xz = np.stack(
        (span, np.full_like(span, 0.5), curve),
        axis=-1,
    )
    report = aircraft_intersection_report(
        make_aircraft(horizontal=plane_xy, vertical=plane_xz)
    )
    assert report.cross_patch_intersection_count > 0
    assert all(
        item.kind == "transverse_crossing"
        for item in report.intersections
    )


def test_coplanar_positive_area_overlap_is_detected():
    aircraft = make_aircraft(
        large=make_plane_xy(0.0, 1.0, 0.0, 1.0),
        small=make_plane_xy(0.25, 0.75, 0.25, 0.75),
    )
    report = aircraft_intersection_report(aircraft)
    assert report.cross_patch_intersection_count > 0
    assert any(
        item.kind == "coplanar_overlap" and item.overlap_area > 0.0
        for item in report.intersections
    )


def test_same_patch_nonadjacent_fold_overlap_is_detected():
    span, curve = np.meshgrid(
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 1.0]),
        indexing="ij",
    )
    folded = np.stack((span, curve, np.zeros_like(span)), axis=-1)
    report = aircraft_intersection_report(
        make_aircraft(folded=folded)
    )
    assert report.self_intersection_count > 0
    assert any(
        item.kind == "coplanar_overlap"
        for item in report.intersections
    )


def test_declared_adjacent_patch_seam_is_not_a_false_intersection():
    aircraft = make_aircraft(
        left=make_plane_xy(0.0, 1.0),
        right=make_plane_xy(1.0, 2.0),
    )
    seam = PatchSeam(
        "left_right",
        "left",
        "span_end",
        "right",
        "span_start",
    )
    report = aircraft_intersection_report(
        aircraft,
        seams={"left_right": seam},
        include_touching=True,
    )
    assert not report.has_intersections


def test_intersection_tolerance_and_seam_mapping_are_validated():
    aircraft = make_aircraft(
        left=make_plane_xy(0.0, 1.0),
        right=make_plane_xy(1.0, 2.0),
    )
    with pytest.raises(ValueError, match="finite and non-negative"):
        aircraft_intersection_report(aircraft, relative_tolerance=np.nan)
    with pytest.raises(ValueError, match="mapping key"):
        aircraft_intersection_report(
            aircraft,
            seams={
                "wrong_key": PatchSeam(
                    "actual_id", "left", "span_end",
                    "right", "span_start"
                )
            },
        )


def test_degenerate_triangles_are_counted_and_skipped():
    points = make_plane_xy()
    points[1, :, :] = points[0, :, :]
    report = aircraft_intersection_report(
        make_aircraft(collapsed=points)
    )
    assert report.degenerate_triangle_count > 0


def test_morphed_intersection_report_checks_intermediate_geometry():
    horizontal = make_plane_xy()
    span, curve = np.meshgrid(
        np.linspace(0.0, 1.0, 2),
        np.linspace(0.0, 1.0, 2),
        indexing="ij",
    )
    vertical_a = np.stack(
        (span, np.full_like(span, 0.5), 1.0 + curve),
        axis=-1,
    )
    vertical_b = np.stack(
        (span, np.full_like(span, 0.5), -2.0 + curve),
        axis=-1,
    )
    endpoint_a = make_aircraft(horizontal=horizontal, vertical=vertical_a)
    endpoint_b = make_aircraft(horizontal=horizontal, vertical=vertical_b)
    report = morphed_aircraft_intersection_report(
        endpoint_a, endpoint_b, 0.5
    )
    assert report.cross_patch_intersection_count > 0


def test_shared_seam_filter_does_not_hide_interior_crossing():
    horizontal = make_plane_xy()
    span, curve = np.meshgrid(
        np.linspace(0.0, 1.0, 2),
        np.linspace(0.0, 1.0, 2),
        indexing="ij",
    )
    folded_patch = np.stack(
        (1.0 - span, curve, span * (curve - 0.5)),
        axis=-1,
    )
    aircraft = make_aircraft(
        horizontal=horizontal,
        folded=folded_patch,
    )
    seam = PatchSeam(
        "shared_edge",
        "horizontal",
        "span_end",
        "folded",
        "span_start",
    )
    report = aircraft_intersection_report(
        aircraft,
        seams={"shared_edge": seam},
    )
    assert report.cross_patch_intersection_count > 0
    assert any(
        item.kind == "transverse_crossing"
        for item in report.intersections
    )
