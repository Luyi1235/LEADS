import numpy as np
import pytest

from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch
from cross_layout_morphing.geometry.quality import (
    aircraft_quality_metrics,
    assert_aircraft_quality,
    assert_surface_quality,
    surface_quality_metrics,
)
from cross_layout_morphing.geometry.sections import SectionedSurface


def make_plane():
    span = np.linspace(0.0, 1.0, 4)
    curve = np.linspace(0.0, 1.0, 5)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")
    points = np.stack((span_mesh, curve_mesh, np.zeros_like(span_mesh)), axis=-1)
    return SectionedSurface(span, curve, points)


def make_collapsed_surface():
    span = np.linspace(0.0, 1.0, 3)
    curve = np.linspace(0.0, 1.0, 3)
    points = np.zeros((3, 3, 3))
    points[:, :, 0] = span[:, None]
    return SectionedSurface(span, curve, points)


def test_regular_planar_surface_has_positive_edges_and_panel_area():
    metrics = surface_quality_metrics(make_plane())
    assert metrics.is_valid
    assert metrics.minimum_edge_length > 0.0
    assert metrics.minimum_panel_area > 0.0
    assert metrics.degenerate_edge_count == 0
    assert metrics.degenerate_panel_count == 0


def test_collapsed_surface_is_detected():
    metrics = surface_quality_metrics(make_collapsed_surface())
    assert not metrics.is_valid
    assert metrics.degenerate_edge_count > 0
    assert metrics.degenerate_panel_count > 0
    with pytest.raises(ValueError, match="degenerate geometry"):
        assert_surface_quality(make_collapsed_surface())


def test_quality_tolerance_must_be_non_negative_and_finite():
    with pytest.raises(ValueError, match="finite and non-negative"):
        surface_quality_metrics(make_plane(), relative_tolerance=-1.0)
    with pytest.raises(ValueError, match="finite and non-negative"):
        surface_quality_metrics(make_plane(), relative_tolerance=np.nan)


def test_aircraft_quality_report_is_per_patch_and_assertable():
    good = make_plane()
    bad = make_collapsed_surface()
    aircraft = AircraftGeometry(
        {
            "centerbody": SurfacePatch("centerbody", "centerbody", good),
            "left_wing": SurfacePatch(
                "left_wing", "wing", bad, parent_id="centerbody"
            ),
        }
    )
    report = aircraft_quality_metrics(aircraft)
    assert report["centerbody"].is_valid
    assert not report["left_wing"].is_valid
    with pytest.raises(ValueError, match="left_wing"):
        assert_aircraft_quality(aircraft)


def test_aircraft_quality_assertion_returns_all_valid_patch_metrics():
    aircraft = AircraftGeometry(
        {"main_wing": SurfacePatch("main_wing", "wing", make_plane())}
    )
    report = assert_aircraft_quality(aircraft)
    assert tuple(report) == ("main_wing",)
    assert report["main_wing"].is_valid
