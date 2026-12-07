import numpy as np
import pytest

from cross_layout_morphing.adapters.sectioned_vlm import (
    RCAIDE_VLM_LATTICE_FIELDS,
    VLMDistribution,
    sectioned_aircraft_to_vlm_distribution,
)
from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch
from cross_layout_morphing.geometry.sections import SectionedSurface


def make_surface(*, side=1.0, chord=1.0, role="wing"):
    span = np.linspace(0.0, 1.0, 3)
    curve = np.linspace(0.0, 1.0, 4)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")
    points = np.stack(
        (chord * curve_mesh, side * span_mesh, np.zeros_like(span_mesh)),
        axis=-1,
    )
    return SurfacePatch(
        "surface",
        role,
        SectionedSurface(span, curve, points),
    )


def make_aircraft():
    patch = make_surface()
    return AircraftGeometry({"surface": patch}, name="vlm-test")


def test_sectioned_surface_builds_complete_case_indexed_vlm_lattice():
    distribution = sectioned_aircraft_to_vlm_distribution(
        make_aircraft(), n_cases=2
    )

    assert isinstance(distribution, VLMDistribution)
    assert set(RCAIDE_VLM_LATTICE_FIELDS).issubset(distribution)
    assert distribution.XA1.shape == (2, 6)
    assert distribution.XC.shape == (2, 6)
    assert distribution.normals.shape == (2, 6, 3)
    assert distribution.chord_lengths.shape == (2, 6)
    assert distribution.n_sw.shape == (2, 1)
    assert distribution.n_cw.shape == (2, 1)
    assert distribution.chordwise_breaks.shape == (2, 2)
    assert distribution.spanwise_breaks.shape == (2, 1)
    assert distribution.n_cp == 6
    assert distribution.n_w == 1
    assert distribution.n_f == 0


def test_flat_rectangular_patch_has_expected_vlm_panel_geometry():
    distribution = sectioned_aircraft_to_vlm_distribution(make_aircraft())

    np.testing.assert_allclose(
        distribution.normals[0],
        np.tile(np.array([0.0, 0.0, 1.0]), (6, 1)),
    )
    np.testing.assert_allclose(distribution.chord_lengths[0], 1.0)
    np.testing.assert_allclose(distribution.tangent_incidence_angle[0], 0.0)
    np.testing.assert_allclose(distribution.D[0], 0.5)
    np.testing.assert_allclose(distribution.wing_areas[0], 1.0)
    np.testing.assert_array_equal(
        distribution.chordwise_breaks[0], np.array([0, 3])
    )
    np.testing.assert_array_equal(
        distribution.spanwise_breaks[0], np.array([0])
    )
    np.testing.assert_array_equal(
        distribution.leading_edge_indices[0],
        np.array([True, False, False, True, False, False]),
    )
    np.testing.assert_array_equal(
        distribution.trailing_edge_indices[0],
        np.array([False, False, True, False, False, True]),
    )


def test_multiple_explicit_half_surfaces_concatenate_with_independent_strip_ids():
    left = make_surface(side=-1.0)
    right = make_surface(side=1.0)
    left = SurfacePatch("left", "wing", left.surface)
    right = SurfacePatch("right", "wing", right.surface)
    aircraft = AircraftGeometry({"left": left, "right": right})

    distribution = sectioned_aircraft_to_vlm_distribution(aircraft)

    assert distribution.n_w == 2
    assert distribution.n_cp == 12
    np.testing.assert_array_equal(distribution.n_sw[0], [2, 2])
    np.testing.assert_array_equal(distribution.n_cw[0], [3, 3])
    np.testing.assert_array_equal(distribution.spanwise_breaks[0], [0, 2])
    np.testing.assert_array_equal(
        distribution.chordwise_breaks[0], [0, 3, 6, 9]
    )
    np.testing.assert_allclose(distribution.normals[0, :, 2], 1.0)
    np.testing.assert_allclose(distribution.wing_areas[0], [1.0, 1.0])
    np.testing.assert_array_equal(
        distribution.surface_ID[0],
        np.array([1] * 6 + [2] * 6),
    )


def test_vertical_tail_role_uses_vertical_projected_span_for_area():
    horizontal = make_surface(role="wing")
    vertical_points = np.stack(
        (
            np.broadcast_to(np.linspace(0.0, 1.0, 4), (3, 4)),
            np.zeros((3, 4)),
            np.broadcast_to(np.linspace(0.0, 1.0, 3)[:, None], (3, 4)),
        ),
        axis=-1,
    )
    vertical_surface = SectionedSurface(
        horizontal.surface.span_eta,
        horizontal.surface.curve_eta,
        vertical_points,
    )
    aircraft = AircraftGeometry(
        {
            "horizontal": SurfacePatch("horizontal", "wing", horizontal.surface),
            "vertical": SurfacePatch("vertical", "vertical_tail", vertical_surface),
        }
    )
    distribution = sectioned_aircraft_to_vlm_distribution(aircraft)
    np.testing.assert_allclose(distribution.wing_areas[0], [1.0, 1.0])


def test_vlm_distribution_rejects_invalid_point_arrays():
    aircraft = make_aircraft()
    bad_points = {"surface": np.zeros((2, 2, 3))}
    with pytest.raises(ValueError, match="must have shape"):
        sectioned_aircraft_to_vlm_distribution(aircraft, bad_points)


def test_vlm_distribution_rejects_unknown_vortex_lift_patch_ids():
    with pytest.raises(ValueError, match="unknown patch IDs"):
        sectioned_aircraft_to_vlm_distribution(
            make_aircraft(), vortex_lift={"missing": True}
        )


def test_vlm_distribution_rejects_degenerate_numpy_panels():
    aircraft = make_aircraft()
    points = np.zeros_like(aircraft.patches["surface"].surface.points)
    with pytest.raises(ValueError, match="degenerate panel"):
        sectioned_aircraft_to_vlm_distribution(
            aircraft, {"surface": points}
        )


def test_native_component_metadata_preserves_tail_vortex_lift_and_surface_groups():
    patches = {}
    for patch_id, role, component, side, symmetric, vortex_lift in (
        ("ht:positive", "horizontal_tail", "ht", "positive", True, True),
        ("ht:negative", "horizontal_tail", "ht", "negative", True, True),
        ("vt:positive", "vertical_tail", "vt", "positive", False, False),
        ("fuse:positive", "fuselage_vlm_surface", "fuse", "positive", True, False),
        ("fuse:negative", "fuselage_vlm_surface", "fuse", "negative", True, False),
    ):
        surface = make_surface(role=role).surface
        patches[patch_id] = SurfacePatch(
            patch_id,
            role,
            surface,
            component_id=component,
            side=side,
            symmetric=symmetric,
            vortex_lift=vortex_lift,
        )
    aircraft = AircraftGeometry(patches)
    order = (
        "ht:positive",
        "ht:negative",
        "vt:positive",
        "fuse:positive",
        "fuse:negative",
    )
    distribution = sectioned_aircraft_to_vlm_distribution(
        aircraft, patch_order=order
    )
    np.testing.assert_array_equal(
        distribution.horizontal_tail[0], [1, 1, 0, 0, 0]
    )
    np.testing.assert_array_equal(
        distribution.vortex_lift[0], [True, True, False, False, False]
    )
    np.testing.assert_array_equal(
        distribution.symmetric_wings[0], [1, 0, 1]
    )
    np.testing.assert_array_equal(
        distribution.vertical_wing[0], [0, 1, 0]
    )
    np.testing.assert_array_equal(
        distribution.surface_ID[0],
        np.array([1] * 6 + [-1] * 6 + [2] * 6 + [3] * 6 + [-3] * 6),
    )
    assert distribution.n_w == 5
    assert distribution.n_f == 2
    assert distribution.counter == 3


def test_sectioned_vlm_rejects_incomplete_patch_order():
    aircraft = make_aircraft()
    with pytest.raises(ValueError, match="every patch ID exactly once"):
        sectioned_aircraft_to_vlm_distribution(
            aircraft, patch_order=("missing",)
        )
