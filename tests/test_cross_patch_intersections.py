import numpy as np
import pytest

from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch
from cross_layout_morphing.geometry.patch_intersections import (
    aircraft_cross_patch_intersection_metrics,
    assert_no_cross_patch_intersections,
    cross_patch_intersection_metrics,
    morphed_aircraft_cross_patch_intersection_metrics,
)
from cross_layout_morphing.geometry.quality import PatchSeam
from cross_layout_morphing.geometry.sections import SectionedSurface


def make_surface(x_start, x_end, *, z_offset=0.0):
    span = np.linspace(0.0, 1.0, 5)
    curve = np.linspace(0.0, 1.0, 5)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")
    points = np.stack(
        (
            x_start + (x_end - x_start) * span_mesh,
            curve_mesh,
            np.full_like(span_mesh, z_offset),
        ),
        axis=-1,
    )
    return SectionedSurface(span, curve, points)


def make_aircraft(b_start, b_end, *, z_offset=0.0):
    return AircraftGeometry(
        {
            "a": SurfacePatch("a", "centerbody", make_surface(0.0, 1.0)),
            "b": SurfacePatch(
                "b", "outer_wing", make_surface(b_start, b_end, z_offset=z_offset)
            ),
        }
    )


def seam():
    return {
        "ab": PatchSeam(
            "ab", "a", "span_end", "b", "span_start"
        )
    }


def test_declared_shared_seam_contact_is_not_reported_as_intersection():
    geometry = make_aircraft(1.0, 2.0)
    metrics = cross_patch_intersection_metrics(
        geometry, "a", "b", seams=seam()
    )

    assert not metrics.is_intersecting
    assert metrics.seam_contact_count > 0
    assert metrics.intersection_count == 0
    assert_no_cross_patch_intersections(geometry, seams=seam())


def test_unregistered_touching_patches_are_reported():
    geometry = make_aircraft(1.0, 2.0)
    metrics = cross_patch_intersection_metrics(geometry, "a", "b")

    assert metrics.is_intersecting
    assert metrics.intersection_count > 0


def test_coplanar_area_overlap_is_reported_even_at_declared_seam():
    geometry = make_aircraft(0.5, 1.5)
    metrics = cross_patch_intersection_metrics(
        geometry, "a", "b", seams=seam()
    )

    assert metrics.is_intersecting
    assert metrics.intersection_count > 0
    with pytest.raises(ValueError, match="cross-patch intersections"):
        assert_no_cross_patch_intersections(geometry, seams=seam())


def test_separated_parallel_patches_have_no_intersections():
    geometry = make_aircraft(1.0, 2.0, z_offset=0.1)
    metrics = cross_patch_intersection_metrics(
        geometry, "a", "b", seams=seam()
    )
    assert not metrics.is_intersecting
    assert metrics.intersection_count == 0


def test_aircraft_pair_report_covers_each_unordered_patch_pair():
    geometry = AircraftGeometry(
        {
            "a": SurfacePatch("a", "body", make_surface(0.0, 1.0)),
            "b": SurfacePatch("b", "wing", make_surface(1.0, 2.0)),
            "c": SurfacePatch("c", "tail", make_surface(3.0, 4.0)),
        }
    )
    report = aircraft_cross_patch_intersection_metrics(geometry)
    assert set(report) == {("a", "b"), ("a", "c"), ("b", "c")}
    assert report[("a", "b")].is_intersecting
    assert not report[("a", "c")].is_intersecting
    assert not report[("b", "c")].is_intersecting


def test_morphed_cross_patch_intersection_check_uses_requested_fraction():
    aircraft_a = make_aircraft(2.0, 3.0)
    aircraft_b = make_aircraft(0.5, 1.5)
    start = morphed_aircraft_cross_patch_intersection_metrics(
        aircraft_a, aircraft_a, 0.0
    )
    end = morphed_aircraft_cross_patch_intersection_metrics(
        aircraft_a, aircraft_b, 1.0
    )
    assert not start[("a", "b")].is_intersecting
    assert end[("a", "b")].is_intersecting
