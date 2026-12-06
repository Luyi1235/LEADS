import numpy as np
import pytest

from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch
from cross_layout_morphing.geometry.intersections import (
    aircraft_self_intersection_metrics,
    assert_no_aircraft_self_intersections,
    assert_no_surface_self_intersections,
    morphed_aircraft_self_intersection_metrics,
    surface_self_intersection_metrics,
)
from cross_layout_morphing.geometry.sections import SectionedSurface


def make_plane():
    span = np.linspace(0.0, 1.0, 5)
    curve = np.linspace(0.0, 1.0, 4)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")
    points = np.stack(
        (span_mesh, curve_mesh, np.zeros_like(span_mesh)),
        axis=-1,
    )
    return SectionedSurface(span, curve, points)


def make_folded_overlapping_surface():
    # The first and fourth spanwise strips occupy the same physical region,
    # despite being separated by two intervening strips in parameter space.
    span = np.linspace(0.0, 1.0, 5)
    curve = np.linspace(0.0, 1.0, 4)
    x_station = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
    _, curve_mesh = np.meshgrid(span, curve, indexing="ij")
    x_mesh = np.broadcast_to(x_station[:, None], curve_mesh.shape)
    points = np.stack((x_mesh, curve_mesh, np.zeros_like(curve_mesh)), axis=-1)
    return SectionedSurface(span, curve, points)


def make_aircraft(surface):
    return AircraftGeometry(
        {"lifting_surface": SurfacePatch("lifting_surface", "wing", surface)}
    )


def test_regular_planar_surface_has_no_non_adjacent_intersections():
    metrics = surface_self_intersection_metrics(make_plane())
    assert not metrics.is_self_intersecting
    assert metrics.panel_count == 12
    assert metrics.intersection_count == 0
    assert metrics.intersecting_panel_pairs == ()


def test_non_adjacent_overlapping_strips_are_detected():
    surface = make_folded_overlapping_surface()
    metrics = surface_self_intersection_metrics(surface)

    assert metrics.is_self_intersecting
    assert metrics.intersection_count > 0
    assert ((0, 0), (3, 0)) in metrics.intersecting_panel_pairs

    with pytest.raises(ValueError, match="non-adjacent panel intersection"):
        assert_no_surface_self_intersections(surface)


def test_aircraft_metrics_are_reported_per_patch_and_assertable():
    aircraft = AircraftGeometry(
        {
            "good": SurfacePatch("good", "wing", make_plane()),
            "bad": SurfacePatch(
                "bad", "centerbody", make_folded_overlapping_surface()
            ),
        }
    )
    report = aircraft_self_intersection_metrics(aircraft)
    assert not report["good"].is_self_intersecting
    assert report["bad"].is_self_intersecting

    with pytest.raises(ValueError, match="bad"):
        assert_no_aircraft_self_intersections(aircraft)


def test_morphed_aircraft_intersections_are_checked_at_requested_fraction():
    aircraft_a = make_aircraft(make_plane())
    aircraft_b = make_aircraft(make_folded_overlapping_surface())

    start_report = morphed_aircraft_self_intersection_metrics(
        aircraft_a, aircraft_b, 0.0
    )
    end_report = morphed_aircraft_self_intersection_metrics(
        aircraft_a, aircraft_b, 1.0
    )

    assert not start_report["lifting_surface"].is_self_intersecting
    assert end_report["lifting_surface"].is_self_intersecting


def test_intersection_report_can_be_bounded_without_losing_total_count():
    metrics = surface_self_intersection_metrics(
        make_folded_overlapping_surface(),
        max_reported_pairs=0,
    )
    assert metrics.intersection_count > 0
    assert metrics.intersecting_panel_pairs == ()
    assert metrics.truncated


def test_intersection_inputs_are_validated():
    surface = make_plane()
    with pytest.raises(ValueError, match="finite and non-negative"):
        surface_self_intersection_metrics(surface, relative_tolerance=np.nan)
    with pytest.raises(ValueError, match="non-negative integer"):
        surface_self_intersection_metrics(surface, max_reported_pairs=-1)
