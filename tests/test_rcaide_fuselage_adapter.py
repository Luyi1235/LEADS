from types import SimpleNamespace

import numpy as np
import pytest

from cross_layout_morphing.adapters.rcaide_fuselage import (
    _distribution_to_fuselage_surfaces,
)


def make_distribution(n_spanwise=3, n_chordwise=4):
    shape = (n_spanwise + 1, n_chordwise + 1)
    span, curve = np.meshgrid(
        np.linspace(0.0, 1.0, shape[0]),
        np.linspace(0.0, 1.0, shape[1]),
        indexing="ij",
    )
    x = 20.0 * curve
    y_positive = 2.0 * span + 0.3
    y_negative = -2.0 * span + 0.3
    z = np.zeros(shape)
    return SimpleNamespace(
        X=[x.ravel(), x.ravel()],
        Y=[y_positive.ravel(), y_negative.ravel()],
        Z=[z.ravel(), z.ravel()],
    )


def test_extract_native_fuselage_vlm_surfaces_preserves_both_sides():
    fuselage = SimpleNamespace(width=4.0)
    distribution = make_distribution()
    surfaces = _distribution_to_fuselage_surfaces(
        fuselage,
        distribution,
        3,
        4,
        cosine_spacing=False,
        name_prefix="test_body",
    )

    assert tuple(surfaces) == ("positive", "negative")
    assert surfaces["positive"].points.shape == (4, 5, 3)
    np.testing.assert_allclose(surfaces["positive"].span_eta, [0.0, 1 / 3, 2 / 3, 1.0])
    np.testing.assert_allclose(
        surfaces["positive"].points[:, :, 1],
        distribution.Y[0].reshape(4, 5),
    )
    np.testing.assert_allclose(
        surfaces["negative"].points[:, :, 1],
        distribution.Y[1].reshape(4, 5),
    )


def test_fuselage_extraction_uses_native_cosine_station_parameterization():
    fuselage = SimpleNamespace(width=8.0)
    distribution = make_distribution(n_spanwise=4, n_chordwise=2)
    surfaces = _distribution_to_fuselage_surfaces(
        fuselage,
        distribution,
        4,
        2,
        cosine_spacing=True,
        name_prefix="body",
    )
    expected = np.cos(
        np.linspace(5, 0, 5) * (np.pi / 2.0) / 5
    )
    np.testing.assert_allclose(surfaces["positive"].span_eta, expected, atol=1.0e-14)


def test_fuselage_extraction_rejects_invalid_width_and_node_shapes():
    with pytest.raises(ValueError, match="width"):
        _distribution_to_fuselage_surfaces(
            SimpleNamespace(width=0.0),
            make_distribution(),
            3,
            4,
            cosine_spacing=False,
            name_prefix="bad",
        )

    malformed = SimpleNamespace(X=[np.zeros(2), np.zeros(2)], Y=[np.zeros(2), np.zeros(2)], Z=[np.zeros(2), np.zeros(2)])
    with pytest.raises(ValueError, match="unexpected shape"):
        _distribution_to_fuselage_surfaces(
            SimpleNamespace(width=4.0),
            malformed,
            3,
            4,
            cosine_spacing=False,
            name_prefix="bad",
        )
