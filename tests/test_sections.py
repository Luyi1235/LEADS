import numpy as np
import pytest

from cross_layout_morphing.geometry.sections import (
    SectionedSurface,
    assert_compatible_surfaces,
    morph_section_points,
    morph_surfaces,
    resample_sectioned_surface,
    uniform_parameter_grid,
    validate_morph_parameter,
)


def make_surface(span_eta, curve_eta, offset=0.0, name="test"):
    span, curve = np.meshgrid(span_eta, curve_eta, indexing="ij")
    points = np.stack(
        (
            2.0 * span + 3.0 * curve + offset,
            5.0 * span + offset,
            curve - 0.5 * span + offset,
        ),
        axis=-1,
    )
    return SectionedSurface(span_eta, curve_eta, points, name=name)


def test_uniform_parameter_grid_has_normalized_endpoints():
    span, curve = uniform_parameter_grid(5, 9)
    assert span.shape == (5,)
    assert curve.shape == (9,)
    assert span[0] == 0.0 and span[-1] == 1.0
    assert curve[0] == 0.0 and curve[-1] == 1.0


def test_sectioned_surface_rejects_wrong_point_shape():
    with pytest.raises(ValueError, match="points must have shape"):
        SectionedSurface(
            span_eta=np.array([0.0, 1.0]),
            curve_eta=np.array([0.0, 0.5, 1.0]),
            points=np.zeros((2, 2, 3)),
        )


def test_resampling_reproduces_affine_coordinate_field():
    source = make_surface(
        span_eta=np.array([0.0, 0.2, 1.0]),
        curve_eta=np.array([0.0, 0.3, 0.7, 1.0]),
    )
    target_span = np.array([0.0, 0.1, 0.4, 0.8, 1.0])
    target_curve = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

    resampled = resample_sectioned_surface(
        source, target_span, target_curve
    )
    expected = make_surface(target_span, target_curve).points
    np.testing.assert_allclose(resampled.points, expected, atol=1.0e-12)


def test_morph_endpoints_and_midpoint():
    span, curve = uniform_parameter_grid(4, 6)
    surface_a = make_surface(span, curve, offset=0.0, name="A")
    surface_b = make_surface(span, curve, offset=2.0, name="B")

    at_a = morph_surfaces(surface_a, surface_b, 0.0)
    at_b = morph_surfaces(surface_a, surface_b, 1.0)
    midpoint = morph_surfaces(surface_a, surface_b, 0.5)

    np.testing.assert_allclose(at_a, surface_a.points)
    np.testing.assert_allclose(at_b, surface_b.points)
    np.testing.assert_allclose(
        midpoint, 0.5 * (surface_a.points + surface_b.points)
    )


def test_morph_kernel_supports_array_namespace():
    a = np.zeros((2, 3, 3))
    b = np.ones((2, 3, 3))
    result = morph_section_points(a, b, 0.25, xp=np)
    np.testing.assert_allclose(result, 0.25)


def test_incompatible_surfaces_are_rejected():
    span, curve = uniform_parameter_grid(4, 6)
    a = make_surface(span, curve)
    b = make_surface(span, np.linspace(0.0, 1.0, 7))
    with pytest.raises(ValueError, match="same point-array shape"):
        assert_compatible_surfaces(a, b)


@pytest.mark.parametrize("alpha", [-0.01, 1.01, np.nan, np.inf])
def test_morph_parameter_rejects_out_of_bounds_values(alpha):
    with pytest.raises(ValueError):
        validate_morph_parameter(alpha)


def test_morph_parameter_accepts_scalar():
    assert validate_morph_parameter(0.4) == pytest.approx(0.4)


def test_parameter_grid_must_be_strictly_increasing():
    with pytest.raises(ValueError, match="strictly increasing"):
        SectionedSurface(
            span_eta=np.array([0.0, 0.5, 0.5, 1.0]),
            curve_eta=np.array([0.0, 0.5, 1.0]),
            points=np.zeros((4, 3, 3)),
        )
