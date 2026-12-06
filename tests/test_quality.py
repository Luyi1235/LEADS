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



def make_two_patch_aircraft(seam_gap=0.0):
    span = np.linspace(0.0, 1.0, 4)
    curve = np.linspace(0.0, 1.0, 5)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")

    left_points = np.stack(
        (span_mesh, curve_mesh, np.zeros_like(span_mesh)), axis=-1
    )
    right_points = np.stack(
        (1.0 + span_mesh + seam_gap, curve_mesh, np.zeros_like(span_mesh)), axis=-1
    )
    return AircraftGeometry(
        {
            "left": SurfacePatch(
                "left", "wing", SectionedSurface(span, curve, left_points)
            ),
            "right": SurfacePatch(
                "right", "wing", SectionedSurface(span, curve, right_points)
            ),
        },
        name="two_patch",
    )


def make_joint():
    from cross_layout_morphing.geometry.quality import PatchSeam

    return {
        "left_right": PatchSeam(
            "left_right", "left", "span_end", "right", "span_start"
        )
    }


def test_patch_seam_metrics_detect_closed_and_open_boundaries():
    from cross_layout_morphing.geometry.quality import (
        aircraft_seam_metrics,
        assert_aircraft_seams_closed,
    )

    closed = make_two_patch_aircraft(0.0)
    closed_report = aircraft_seam_metrics(closed, make_joint())
    assert closed_report["left_right"].is_closed
    assert closed_report["left_right"].maximum_gap == pytest.approx(0.0)
    assert_aircraft_seams_closed(closed, make_joint())

    opened = make_two_patch_aircraft(0.015)
    opened_report = aircraft_seam_metrics(opened, make_joint())
    assert not opened_report["left_right"].is_closed
    assert opened_report["left_right"].maximum_gap == pytest.approx(0.015)
    with pytest.raises(ValueError, match="open patch seams"):
        assert_aircraft_seams_closed(opened, make_joint())


def test_patch_seam_supports_reversed_edge_parameterization():
    from cross_layout_morphing.geometry.quality import PatchSeam, compare_patch_seam

    aircraft = make_two_patch_aircraft()
    left = aircraft.patches["left"].surface
    right = aircraft.patches["right"].surface
    reversed_points = right.points[:, ::-1, :]
    reversed_surface = SectionedSurface(
        right.span_eta,
        right.curve_eta,
        reversed_points,
    )
    reversed_aircraft = AircraftGeometry(
        {
            "left": aircraft.patches["left"],
            "right": SurfacePatch("right", "wing", reversed_surface),
        }
    )
    seam = PatchSeam(
        "reversed_joint", "left", "span_end", "right", "span_start",
        reverse_b=True,
    )
    metrics = compare_patch_seam(reversed_aircraft, seam)
    assert metrics.is_closed
    assert metrics.maximum_gap == pytest.approx(0.0)


def test_morphed_seam_gap_is_evaluated_at_intermediate_alpha():
    from cross_layout_morphing.geometry.quality import morphed_aircraft_seam_metrics

    aircraft_a = make_two_patch_aircraft(0.0)
    aircraft_b = make_two_patch_aircraft(0.02)
    report = morphed_aircraft_seam_metrics(
        aircraft_a, aircraft_b, make_joint(), 0.25
    )
    assert report["left_right"].maximum_gap == pytest.approx(0.005)


def test_morphed_patch_quality_metrics_are_available_at_intermediate_alpha():
    from cross_layout_morphing.geometry.quality import morphed_aircraft_quality_metrics

    report = morphed_aircraft_quality_metrics(
        make_two_patch_aircraft(0.0),
        make_two_patch_aircraft(0.02),
        0.5,
    )
    assert set(report) == {"left", "right"}
    assert all(metrics.is_valid for metrics in report.values())


def test_seam_validation_rejects_invalid_edge_names_and_tolerances():
    from cross_layout_morphing.geometry.quality import PatchSeam, compare_patch_seam

    with pytest.raises(ValueError, match="Seam edges"):
        PatchSeam("bad", "left", "leading_edge", "right", "span_start")
    with pytest.raises(ValueError, match="finite and non-negative"):
        compare_patch_seam(make_two_patch_aircraft(), make_joint()["left_right"],
                           relative_tolerance=np.nan)
