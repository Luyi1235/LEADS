import numpy as np
import pytest

from cross_layout_morphing.geometry.sections import (
    SectionedSurface,
    partition_sectioned_surface,
    slice_sectioned_surface,
)


def make_surface():
    span = np.array([0.0, 0.2, 0.5, 0.8, 1.0])
    curve = np.linspace(0.0, 1.0, 4)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")
    points = np.stack(
        (
            2.0 * span_mesh + curve_mesh,
            -span_mesh + 3.0 * curve_mesh,
            span_mesh * curve_mesh,
        ),
        axis=-1,
    )
    return SectionedSurface(span, curve, points)


def test_slice_surface_inserts_interpolated_boundaries_and_local_eta():
    surface = make_surface()
    sliced = slice_sectioned_surface(surface, 0.1, 0.6)
    np.testing.assert_allclose(sliced.span_eta, [0.0, 0.2, 0.8, 1.0])
    expected_global = np.array([0.1, 0.2, 0.5, 0.6])
    for i, eta in enumerate(expected_global):
        expected_x = 2.0 * eta + surface.curve_eta
        np.testing.assert_allclose(sliced.points[i, :, 0], expected_x)
    assert sliced.name.endswith("0.1_0.6")


def test_slice_surface_supports_fixed_station_count():
    sliced = slice_sectioned_surface(
        make_surface(),
        0.25,
        0.75,
        n_span=7,
        name="outer_wing",
    )
    assert sliced.points.shape == (7, 4, 3)
    np.testing.assert_allclose(sliced.span_eta, np.linspace(0.0, 1.0, 7))
    assert sliced.name == "outer_wing"


def test_partition_surface_builds_named_centerbody_and_outer_wing():
    surface = make_surface()
    patches = partition_sectioned_surface(
        surface,
        {
            "centerbody": (0.0, 0.4),
            "outer_wing": (0.4, 1.0),
        },
        n_span={"centerbody": 5, "outer_wing": 8},
    )
    assert tuple(patches) == ("centerbody", "outer_wing")
    assert patches["centerbody"].points.shape == (5, 4, 3)
    assert patches["outer_wing"].points.shape == (8, 4, 3)
    np.testing.assert_allclose(
        patches["centerbody"].points[-1],
        patches["outer_wing"].points[0],
    )


@pytest.mark.parametrize(
    "partitions",
    [
        {},
        {"body": (0.1, 0.5), "wing": (0.5, 1.0)},
        {"body": (0.0, 0.6), "wing": (0.5, 1.0)},
        {"body": (0.0, 0.4), "wing": (0.5, 1.0)},
    ],
)
def test_partition_rejects_gaps_overlaps_or_incomplete_cover(partitions):
    with pytest.raises(ValueError):
        partition_sectioned_surface(make_surface(), partitions)


def test_partition_requires_station_count_for_each_named_patch():
    with pytest.raises(ValueError, match="missing partition"):
        partition_sectioned_surface(
            make_surface(),
            {"body": (0.0, 0.4), "wing": (0.4, 1.0)},
            n_span={"body": 4},
        )


def test_slice_rejects_invalid_bounds_and_resolution():
    with pytest.raises(ValueError, match="Slice bounds"):
        slice_sectioned_surface(make_surface(), 0.8, 0.2)
    with pytest.raises(ValueError, match="at least 2"):
        slice_sectioned_surface(make_surface(), 0.2, 0.8, n_span=1)
