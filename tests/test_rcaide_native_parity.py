import numpy as np
import pytest

from cross_layout_morphing.adapters.rcaide_vlm_validation import (
    compare_vlm_node_arrays,
)
from cross_layout_morphing.geometry.sections import SectionedSurface


def make_surface():
    span = np.linspace(0.0, 1.0, 4)
    curve = np.linspace(0.0, 1.0, 5)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")
    points = np.stack(
        (
            2.0 * span_mesh + curve_mesh,
            -3.0 * span_mesh,
            0.2 * curve_mesh**2,
        ),
        axis=-1,
    )
    return SectionedSurface(span, curve, points)


def test_native_node_comparison_passes_for_identical_coordinates():
    surface = make_surface()
    report = compare_vlm_node_arrays(surface, surface.points.copy())
    assert report.passed
    assert report.node_count == 20
    assert report.max_absolute_error == 0.0
    assert report.rms_error == 0.0


def test_native_node_comparison_reports_coordinate_mismatch():
    surface = make_surface()
    native = surface.points.copy()
    native[2, 3, 1] += 1.0e-4
    report = compare_vlm_node_arrays(surface, native, atol=1.0e-8, rtol=0.0)
    assert not report.passed
    assert report.max_absolute_error == pytest.approx(1.0e-4)
    assert report.rms_error > 0.0


def test_native_node_comparison_rejects_shape_mismatch():
    surface = make_surface()
    with pytest.raises(ValueError, match="same shape"):
        compare_vlm_node_arrays(surface, surface.points[:-1])


def test_native_node_comparison_rejects_non_finite_native_nodes():
    surface = make_surface()
    native = surface.points.copy()
    native[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        compare_vlm_node_arrays(surface, native)


def test_native_node_comparison_rejects_invalid_tolerances():
    surface = make_surface()
    with pytest.raises(ValueError, match="non-negative"):
        compare_vlm_node_arrays(surface, surface.points, atol=-1.0)
