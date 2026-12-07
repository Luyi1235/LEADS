import numpy as np
import pytest

from cross_layout_morphing.geometry.aircraft import (
    AircraftGeometry,
    SurfacePatch,
    assert_compatible_aircraft_geometries,
    morph_aircraft_points,
    resample_aircraft_geometry,
)
from cross_layout_morphing.geometry.sections import SectionedSurface


def make_surface(span_eta, curve_eta, offset=0.0):
    span, curve = np.meshgrid(span_eta, curve_eta, indexing="ij")
    points = np.stack(
        (
            span + curve + offset,
            2.0 * span - curve + offset,
            curve - 0.25 * span + offset,
        ),
        axis=-1,
    )
    return SectionedSurface(span_eta, curve_eta, points)


def make_aircraft(offset=0.0, wing_curve_count=5):
    span = np.array([0.0, 0.5, 1.0])
    body_curve = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    wing_curve = np.linspace(0.0, 1.0, wing_curve_count)
    return AircraftGeometry(
        patches={
            "centerbody": SurfacePatch(
                "centerbody",
                "centerbody",
                make_surface(span, body_curve, offset),
            ),
            "left_wing": SurfacePatch(
                "left_wing",
                "wing",
                make_surface(span, wing_curve, offset),
                parent_id="centerbody",
            ),
            "right_wing": SurfacePatch(
                "right_wing",
                "wing",
                make_surface(span, wing_curve, offset),
                parent_id="centerbody",
            ),
        },
        name="test-aircraft",
    )


def test_aircraft_patch_ids_are_stable_and_sorted():
    aircraft = make_aircraft()
    assert aircraft.patch_ids == ("centerbody", "left_wing", "right_wing")
    assert tuple(aircraft.patches) == aircraft.patch_ids
    with pytest.raises(TypeError):
        aircraft.patches["new_patch"] = aircraft.patches["centerbody"]


def test_aircraft_rejects_unknown_parent():
    surface = make_surface(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="missing parent"):
        AircraftGeometry(
            {"left_wing": SurfacePatch(
                "left_wing", "wing", surface, parent_id="centerbody"
            )}
        )


def test_aircraft_rejects_parent_cycles():
    surface = make_surface(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="acyclic"):
        AircraftGeometry(
            {
                "a": SurfacePatch("a", "wing", surface, parent_id="b"),
                "b": SurfacePatch("b", "body", surface, parent_id="a"),
            }
        )


def test_morph_aircraft_points_preserves_patch_structure_and_endpoints():
    aircraft_a = make_aircraft(offset=0.0)
    aircraft_b = make_aircraft(offset=2.0)

    at_a = morph_aircraft_points(aircraft_a, aircraft_b, 0.0)
    at_b = morph_aircraft_points(aircraft_a, aircraft_b, 1.0)
    midpoint = morph_aircraft_points(aircraft_a, aircraft_b, 0.5)

    assert tuple(at_a) == aircraft_a.patch_ids
    for patch_id in aircraft_a.patch_ids:
        np.testing.assert_allclose(
            at_a[patch_id], aircraft_a.patches[patch_id].surface.points
        )
        np.testing.assert_allclose(
            at_b[patch_id], aircraft_b.patches[patch_id].surface.points
        )
        np.testing.assert_allclose(
            midpoint[patch_id],
            0.5 * (
                aircraft_a.patches[patch_id].surface.points
                + aircraft_b.patches[patch_id].surface.points
            ),
        )


def test_morph_rejects_different_patch_sets():
    aircraft_a = make_aircraft()
    aircraft_b = AircraftGeometry(
        {"centerbody": aircraft_a.patches["centerbody"]},
        name="incomplete",
    )
    with pytest.raises(ValueError, match="same patch IDs"):
        assert_compatible_aircraft_geometries(aircraft_a, aircraft_b)


def test_morph_rejects_mismatched_patch_roles():
    aircraft_a = make_aircraft()
    patches = dict(aircraft_a.patches)
    patches["left_wing"] = SurfacePatch(
        "left_wing", "fuselage", aircraft_a.patches["left_wing"].surface,
        parent_id="centerbody",
    )
    aircraft_b = AircraftGeometry(patches)
    with pytest.raises(ValueError, match="mismatched roles"):
        morph_aircraft_points(aircraft_a, aircraft_b, 0.5)


def test_resample_aircraft_geometry_uses_per_patch_grids():
    source = make_aircraft(offset=1.0)
    target_grids = {
        "centerbody": (
            np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
            np.linspace(0.0, 1.0, 7),
        ),
        "left_wing": (
            np.linspace(0.0, 1.0, 5),
            np.linspace(0.0, 1.0, 9),
        ),
        "right_wing": (
            np.linspace(0.0, 1.0, 5),
            np.linspace(0.0, 1.0, 9),
        ),
    }
    resampled = resample_aircraft_geometry(source, target_grids)
    assert resampled.patch_ids == source.patch_ids
    for patch_id, (span_grid, curve_grid) in target_grids.items():
        patch = resampled.patches[patch_id]
        np.testing.assert_allclose(patch.surface.span_eta, span_grid)
        np.testing.assert_allclose(patch.surface.curve_eta, curve_grid)


def test_resample_requires_grid_for_every_patch():
    source = make_aircraft()
    with pytest.raises(ValueError, match="exactly one grid pair"):
        resample_aircraft_geometry(
            source,
            {"centerbody": (
                np.array([0.0, 1.0]), np.array([0.0, 1.0])
            )},
        )


def test_morph_rejects_mismatched_parent_relationships():
    aircraft_a = make_aircraft()
    patches = dict(aircraft_a.patches)
    patches["left_wing"] = SurfacePatch(
        "left_wing", "wing", aircraft_a.patches["left_wing"].surface
    )
    aircraft_b = AircraftGeometry(patches)
    with pytest.raises(ValueError, match="parent relationships"):
        morph_aircraft_points(aircraft_a, aircraft_b, 0.5)


def test_resampling_preserves_native_component_metadata():
    source = AircraftGeometry({
        "wing:main:negative": SurfacePatch(
            "wing:main:negative",
            "horizontal_tail",
            make_surface(np.array([0.0, 1.0]), np.array([0.0, 1.0])),
            component_id="wing:main",
            side="negative",
            symmetric=True,
            vortex_lift=True,
        )
    })
    resampled = resample_aircraft_geometry(
        source,
        {
            "wing:main:negative": (
                np.linspace(0.0, 1.0, 4),
                np.linspace(0.0, 1.0, 5),
            )
        },
    )
    patch = resampled.patches["wing:main:negative"]
    assert patch.component_id == "wing:main"
    assert patch.side == "negative"
    assert patch.symmetric is True
    assert patch.vortex_lift is True


def test_morph_rejects_mismatched_vortex_lift_physics():
    aircraft_a = make_aircraft()
    patches = dict(aircraft_a.patches)
    original = patches["left_wing"]
    patches["left_wing"] = SurfacePatch(
        "left_wing",
        original.role,
        original.surface,
        parent_id=original.parent_id,
        vortex_lift=True,
    )
    aircraft_b = AircraftGeometry(patches)
    with pytest.raises(ValueError, match="mismatched vortex-lift settings"):
        morph_aircraft_points(aircraft_a, aircraft_b, 0.5)
