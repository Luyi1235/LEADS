import numpy as np
import pytest

from cross_layout_morphing import (
    canonicalize_layout,
    geometry_validity,
    make_layout,
    mean_aerodynamic_chord,
    morph_layouts,
    planform_area,
    validate_layout,
)


def _layout_a():
    return make_layout(
        eta=[0.0, 0.35, 1.0],
        leading_edge_x=[0.0, 0.35, 1.4],
        leading_edge_z=[0.0, 0.04, 0.12],
        chord=[5.0, 3.4, 1.2],
        twist=[0.02, 0.0, -0.04],
        thickness_to_chord=[0.14, 0.13, 0.10],
        span=28.0,
        origin=(2.0, 0.0, 0.5),
        symmetric=True,
    )


def _layout_b():
    return make_layout(
        eta=[0.0, 0.2, 0.55, 0.8, 1.0],
        leading_edge_x=[0.0, 0.5, 1.6, 2.6, 3.4],
        leading_edge_z=[0.0, 0.03, 0.13, 0.24, 0.3],
        chord=[6.0, 4.7, 3.0, 1.8, 0.9],
        twist=[0.04, 0.02, -0.01, -0.04, -0.06],
        thickness_to_chord=[0.16, 0.15, 0.13, 0.11, 0.09],
        span=32.0,
        origin=(1.0, 0.0, 0.2),
        symmetric=True,
    )


def test_canonicalization_maps_different_section_counts_to_fixed_shape():
    a = canonicalize_layout(_layout_a(), n_sections=13)
    b = canonicalize_layout(_layout_b(), n_sections=13)

    assert a.sections.eta.shape == (13,)
    assert b.sections.eta.shape == (13,)
    assert np.array_equal(a.sections.eta, b.sections.eta)
    np.testing.assert_allclose(a.sections.chord[[0, -1]], [5.0, 1.2])
    np.testing.assert_allclose(b.sections.chord[[0, -1]], [6.0, 0.9])


def test_morph_endpoints_and_intermediate_geometry():
    a = canonicalize_layout(_layout_a(), n_sections=9)
    b = canonicalize_layout(_layout_b(), n_sections=9)

    at_a = morph_layouts(a, b, 0.0)
    at_b = morph_layouts(a, b, 1.0)
    middle = morph_layouts(a, b, 0.5)

    np.testing.assert_allclose(at_a.sections.chord, a.sections.chord)
    np.testing.assert_allclose(at_b.sections.chord, b.sections.chord)
    np.testing.assert_allclose(middle.sections.chord, 0.5 * (a.sections.chord + b.sections.chord))
    assert middle.sections.chord.shape == (9,)
    assert middle.sections.leading_edge_x.shape == (9,)
    assert middle.span == pytest.approx(30.0)
    np.testing.assert_allclose(middle.origin, [1.5, 0.0, 0.35])


def test_smoothstep_has_zero_slope_weight_at_endpoints():
    a = canonicalize_layout(_layout_a(), n_sections=7)
    b = canonicalize_layout(_layout_b(), n_sections=7)
    smooth = morph_layouts(a, b, 0.25, smoothstep=True)
    eased = morph_layouts(a, b, 0.15625)
    linear = morph_layouts(a, b, 0.25)
    np.testing.assert_allclose(smooth.sections.chord, eased.sections.chord)
    assert not np.allclose(smooth.sections.chord, linear.sections.chord)


def test_geometry_checks_and_planform_integrals():
    layout = _layout_a()
    status = geometry_validity(layout)
    assert bool(status.is_valid)
    assert bool(status.positive_span)
    assert bool(status.positive_chord)
    assert planform_area(layout) == pytest.approx(28.0 * (0.35 * (5.0 + 3.4) / 2 + 0.65 * (3.4 + 1.2) / 2))
    assert 1.2 < mean_aerodynamic_chord(layout) < 5.0


def test_invalid_section_data_is_rejected():
    with pytest.raises(ValueError, match="strictly increasing"):
        make_layout(eta=[0.0, 0.5, 0.5, 1.0], leading_edge_x=[0, 0, 0, 0], chord=[4, 3, 2, 1], span=20)
    with pytest.raises(ValueError, match="positive"):
        make_layout(eta=[0.0, 1.0], leading_edge_x=[0, 1], chord=[4, 0], span=20)


def test_morph_requires_a_shared_canonical_grid_and_same_orientation():
    a = canonicalize_layout(_layout_a(), n_sections=7)
    b = canonicalize_layout(_layout_b(), n_sections=8)
    with pytest.raises(ValueError, match="same eta grid"):
        morph_layouts(a, b, 0.5)

    vertical = make_layout(
        eta=[0.0, 1.0], leading_edge_x=[0.0, 0.1], chord=[2.0, 1.0],
        span=8.0, symmetric=True, vertical=True,
    )
    with pytest.raises(ValueError, match="orientation"):
        morph_layouts(a, canonicalize_layout(vertical, n_sections=7), 0.5)


def test_weight_must_be_scalar_in_unit_interval():
    a = canonicalize_layout(_layout_a(), n_sections=5)
    b = canonicalize_layout(_layout_b(), n_sections=5)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        morph_layouts(a, b, 1.1)
    with pytest.raises(ValueError, match="scalar"):
        morph_layouts(a, b, np.array([0.2, 0.8]))
