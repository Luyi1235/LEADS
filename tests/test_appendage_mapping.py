import numpy as np
import pytest

from cross_layout_morphing.geometry.appendage_mapping import (
    SplitMergeSurfaceCorrespondence,
    map_surface_to_reference_frame,
    merge_surfaces_to_reference_frame,
    split_surface_to_reference_frames,
)
from cross_layout_morphing.geometry.sections import SectionedSurface
from cross_layout_morphing.geometry.quality import surface_quality_metrics


def make_surface(origin, chord, span, *, n_span=4, n_curve=5, name="surface"):
    span_eta = np.linspace(0.0, 1.0, n_span)
    curve_eta = np.linspace(0.0, 1.0, n_curve)
    points = np.empty((n_span, n_curve, 3), dtype=float)
    normal = np.cross(chord, span)
    normal = normal / np.linalg.norm(normal)
    for i, eta in enumerate(span_eta):
        for j, xi in enumerate(curve_eta):
            points[i, j] = (
                np.asarray(origin)
                + xi * np.asarray(chord)
                + eta * np.asarray(span)
                + 0.04 * np.sin(np.pi * xi) * normal
            )
    return SectionedSurface(span_eta, curve_eta, points, name=name)


def test_map_surface_aligns_root_frame_and_matches_reference_dimensions():
    source = make_surface(
        (0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 0.0, 4.0),
        n_span=5, n_curve=6, name="central-fin",
    )
    reference = make_surface(
        (3.0, -2.0, 1.0), (1.0, 0.0, 0.0), (0.0, 0.0, 2.0),
        n_span=7, n_curve=4, name="twin-fin-positive",
    )

    mapped = map_surface_to_reference_frame(source, reference)

    assert mapped.points.shape == reference.points.shape
    np.testing.assert_allclose(mapped.span_eta, reference.span_eta)
    np.testing.assert_allclose(mapped.curve_eta, reference.curve_eta)
    np.testing.assert_allclose(mapped.points[0, 0], reference.points[0, 0])
    np.testing.assert_allclose(mapped.points[0, -1], reference.points[0, -1])
    np.testing.assert_allclose(mapped.points[-1, 0], reference.points[-1, 0])
    assert surface_quality_metrics(mapped).is_valid


def test_split_and_merge_correspondence_maps_central_fin_to_twin_pair():
    central = make_surface(
        (0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 0.0, 3.0),
        name="central-fin",
    )
    positive = make_surface(
        (1.0, 2.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.5),
        name="twin-positive",
    )
    negative = make_surface(
        (1.0, -2.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.5),
        name="twin-negative",
    )
    targets = {
        "twin_fin:positive": positive,
        "twin_fin:negative": negative,
    }
    mapping = SplitMergeSurfaceCorrespondence(
        "central_fin:positive",
        ("twin_fin:positive", "twin_fin:negative"),
    )

    split = mapping.split_source_surface(central, targets)
    assert set(split) == set(targets)
    for key in targets:
        np.testing.assert_allclose(split[key].points[0, 0], targets[key].points[0, 0])
        np.testing.assert_allclose(split[key].points[-1, 0], targets[key].points[-1, 0])
        assert surface_quality_metrics(split[key]).is_valid

    merged = mapping.merge_target_surfaces(targets, central)
    assert merged.points.shape == central.points.shape
    np.testing.assert_allclose(merged.points[0, 0], central.points[0, 0])
    np.testing.assert_allclose(merged.points[0, -1], central.points[0, -1])
    np.testing.assert_allclose(merged.points[-1, 0], central.points[-1, 0])
    assert surface_quality_metrics(merged).is_valid


def test_merge_weights_are_normalized_and_validated():
    reference = make_surface((0, 0, 0), (1, 0, 0), (0, 0, 2))
    a = make_surface((0, 1, 0), (1, 0, 0), (0, 0, 2))
    b = make_surface((0, -1, 0), (1, 0, 0), (0, 0, 2))
    merged = merge_surfaces_to_reference_frame(
        {"a": a, "b": b}, reference, weights={"a": 3.0, "b": 1.0}
    )
    np.testing.assert_allclose(merged.points, reference.points)

    with pytest.raises(ValueError, match="exactly the source keys"):
        merge_surfaces_to_reference_frame(
            {"a": a, "b": b}, reference, weights={"a": 1.0}
        )
    with pytest.raises(ValueError, match="positive sum"):
        merge_surfaces_to_reference_frame(
            {"a": a, "b": b}, reference, weights=(0.0, 0.0)
        )


def test_split_merge_correspondence_rejects_incomplete_target_inventory():
    mapping = SplitMergeSurfaceCorrespondence(
        "central_fin:positive",
        ("twin_fin:positive", "twin_fin:negative"),
    )
    central = make_surface((0, 0, 0), (1, 0, 0), (0, 0, 1))
    target = make_surface((1, 1, 0), (1, 0, 0), (0, 0, 1))
    with pytest.raises(ValueError, match="match target_patch_ids"):
        mapping.split_source_surface(central, {"twin_fin:positive": target})
