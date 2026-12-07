from collections import OrderedDict

import numpy as np
import pytest

from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch
from cross_layout_morphing.geometry.correspondence import (
    PatchCorrespondence,
    PatchSource,
    build_corresponding_aircraft_pair,
)
from cross_layout_morphing.geometry.sections import SectionedSurface, morph_surfaces


def make_surface(offset=0.0, n_span=6, n_curve=7):
    span = np.linspace(0.0, 1.0, n_span)
    curve = np.linspace(0.0, 1.0, n_curve)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")
    points = np.stack(
        (
            span_mesh + curve_mesh + offset,
            2.0 * span_mesh - curve_mesh,
            span_mesh * curve_mesh + offset,
        ),
        axis=-1,
    )
    return SectionedSurface(span, curve, points)


def make_737_and_bwb():
    aircraft_737 = AircraftGeometry(
        {
            "fuselage:body:positive": SurfacePatch(
                "fuselage:body:positive",
                "fuselage_vlm_surface",
                make_surface(0.0, n_span=5, n_curve=9),
            ),
            "wing:main_wing:positive": SurfacePatch(
                "wing:main_wing:positive",
                "wing",
                make_surface(1.0, n_span=8, n_curve=7),
            ),
        },
        name="737",
    )
    aircraft_bwb = AircraftGeometry(
        {
            "wing:main_wing:positive": SurfacePatch(
                "wing:main_wing:positive",
                "blended_wing_body",
                make_surface(2.0, n_span=11, n_curve=13),
            ),
        },
        name="BWB",
    )
    return aircraft_737, aircraft_bwb


def make_correspondences():
    return {
        "centerbody": PatchCorrespondence(
            patch_id="centerbody",
            role="centerbody",
            source_a=PatchSource("fuselage:body:positive"),
            source_b=PatchSource(
                "wing:main_wing:positive",
                span_interval=(0.0, 0.25),
            ),
            n_span=6,
            n_curve=9,
        ),
        "outer_wing": PatchCorrespondence(
            patch_id="outer_wing",
            role="wing",
            source_a=PatchSource(
                "wing:main_wing:positive",
                span_interval=(0.1, 1.0),
            ),
            source_b=PatchSource(
                "wing:main_wing:positive",
                span_interval=(0.25, 1.0),
            ),
            n_span=10,
            n_curve=9,
        ),
    }


def test_build_corresponding_pair_maps_different_source_patch_sets():
    aircraft_737, aircraft_bwb = make_737_and_bwb()
    aligned_737, aligned_bwb = build_corresponding_aircraft_pair(
        aircraft_737,
        aircraft_bwb,
        make_correspondences(),
    )

    assert aligned_737.patch_ids == ("centerbody", "outer_wing")
    assert aligned_bwb.patch_ids == aligned_737.patch_ids
    assert aligned_737.patches["centerbody"].surface.points.shape == (6, 9, 3)
    assert aligned_bwb.patches["centerbody"].surface.points.shape == (6, 9, 3)
    assert aligned_737.patches["outer_wing"].surface.points.shape == (10, 9, 3)
    assert aligned_bwb.patches["outer_wing"].surface.points.shape == (10, 9, 3)


def test_corresponding_pair_is_morphable_and_preserves_exact_endpoints():
    aircraft_737, aircraft_bwb = make_737_and_bwb()
    aligned_737, aligned_bwb = build_corresponding_aircraft_pair(
        aircraft_737,
        aircraft_bwb,
        make_correspondences(),
    )

    start = {
        patch_id: morph_surfaces(
            aligned_737.patches[patch_id].surface,
            aligned_bwb.patches[patch_id].surface,
            0.0,
        )
        for patch_id in aligned_737.patch_ids
    }
    end = {
        patch_id: morph_surfaces(
            aligned_737.patches[patch_id].surface,
            aligned_bwb.patches[patch_id].surface,
            1.0,
        )
        for patch_id in aligned_737.patch_ids
    }
    for patch_id in aligned_737.patch_ids:
        np.testing.assert_allclose(
            start[patch_id], aligned_737.patches[patch_id].surface.points
        )
        np.testing.assert_allclose(
            end[patch_id], aligned_bwb.patches[patch_id].surface.points
        )


def test_correspondence_can_reverse_curve_order():
    aircraft_737, aircraft_bwb = make_737_and_bwb()
    correspondence = {
        "body": PatchCorrespondence(
            "body",
            "body",
            PatchSource("fuselage:body:positive"),
            PatchSource("wing:main_wing:positive", reverse_curve=True),
            n_span=5,
            n_curve=9,
        )
    }
    aligned_a, aligned_b = build_corresponding_aircraft_pair(
        aircraft_737, aircraft_bwb, correspondence
    )
    eta = np.linspace(0.0, 1.0, 5)
    expected = np.stack(
        (eta + 3.0, 2.0 * eta - 1.0, eta + 2.0),
        axis=-1,
    )
    np.testing.assert_allclose(
        aligned_b.patches["body"].surface.points[:, 0, :],
        expected,
    )


def test_correspondence_rejects_missing_sources_and_mismatched_mapping_keys():
    aircraft_737, aircraft_bwb = make_737_and_bwb()
    missing = {
        "body": PatchCorrespondence(
            "body",
            "body",
            PatchSource("not_a_patch"),
            PatchSource("wing:main_wing:positive"),
            n_span=4,
            n_curve=4,
        )
    }
    with pytest.raises(KeyError, match="missing from aircraft_a"):
        build_corresponding_aircraft_pair(aircraft_737, aircraft_bwb, missing)

    mismatched = {
        "wrong_key": PatchCorrespondence(
            "body",
            "body",
            PatchSource("fuselage:body:positive"),
            PatchSource("wing:main_wing:positive"),
            n_span=4,
            n_curve=4,
        )
    }
    with pytest.raises(ValueError, match="does not match canonical"):
        build_corresponding_aircraft_pair(aircraft_737, aircraft_bwb, mismatched)


def test_patch_source_and_correspondence_validate_intervals_and_grids():
    with pytest.raises(ValueError, match="span_interval"):
        PatchSource("wing", span_interval=(0.8, 0.2))
    with pytest.raises(ValueError, match="n_span"):
        PatchCorrespondence(
            "body", "body",
            PatchSource("a"), PatchSource("b"),
            n_span=1, n_curve=4,
        )


def test_corresponding_pair_supports_jax_differentiation():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from cross_layout_morphing.geometry.aircraft import morph_aircraft_points

    aircraft_737, aircraft_bwb = make_737_and_bwb()
    aligned_737, aligned_bwb = build_corresponding_aircraft_pair(
        aircraft_737,
        aircraft_bwb,
        make_correspondences(),
    )

    def objective(alpha):
        morphed = morph_aircraft_points(
            aligned_737,
            aligned_bwb,
            alpha,
            xp=jnp,
        )
        return sum(jnp.sum(points * points) for points in morphed.values())

    gradient = jax.jit(jax.grad(objective))(0.37)
    assert np.isfinite(np.asarray(gradient))


def test_correspondence_requires_explicit_vortex_lift_choice_when_sources_differ():
    source_a = AircraftGeometry({
        "a": SurfacePatch(
            "a", "wing", make_surface(), vortex_lift=False
        )
    })
    source_b = AircraftGeometry({
        "b": SurfacePatch(
            "b", "wing", make_surface(1.0), vortex_lift=True
        )
    })
    correspondence = {
        "canonical": PatchCorrespondence(
            "canonical",
            "wing",
            PatchSource("a"),
            PatchSource("b"),
            n_span=5,
            n_curve=5,
        )
    }
    with pytest.raises(ValueError, match="different vortex_lift settings"):
        build_corresponding_aircraft_pair(
            source_a, source_b, correspondence
        )

    explicit = {
        "canonical": PatchCorrespondence(
            "canonical",
            "wing",
            PatchSource("a"),
            PatchSource("b"),
            n_span=5,
            n_curve=5,
            vortex_lift=True,
        )
    }
    aligned_a, aligned_b = build_corresponding_aircraft_pair(
        source_a, source_b, explicit
    )
    assert aligned_a.patches["canonical"].vortex_lift is True
    assert aligned_b.patches["canonical"].vortex_lift is True
