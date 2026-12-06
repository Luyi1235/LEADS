import numpy as np
import pytest

from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch
from cross_layout_morphing.geometry.continuity import (
    aircraft_seam_continuity_metrics,
    aircraft_seam_continuity_residuals,
    assert_aircraft_seams_c1,
    c1_constrained_morph_points,
    constrain_aircraft_seam_tangents,
    morphed_aircraft_seam_continuity_metrics,
    seam_continuity_penalty,
)
from cross_layout_morphing.geometry.quality import PatchSeam
from cross_layout_morphing.geometry.sections import SectionedSurface


def make_surface(x_start, x_end, *, z_slope=0.0, reverse_curve=False):
    span = np.linspace(0.0, 1.0, 5)
    curve = np.linspace(0.0, 1.0, 7)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")
    x = x_start + (x_end - x_start) * span_mesh
    y = 1.0 - curve_mesh if reverse_curve else curve_mesh
    z = z_slope * (x - x_start)
    points = np.stack((x, y, z), axis=-1)
    return SectionedSurface(span, curve, points)


def make_pair(*, b_end=2.0, z_slope=0.0, reverse_curve=False):
    a = make_surface(0.0, 1.0)
    b = make_surface(1.0, b_end, z_slope=z_slope, reverse_curve=reverse_curve)
    geometry = AircraftGeometry(
        {
            "a": SurfacePatch("a", "centerbody", a),
            "b": SurfacePatch("b", "outer_wing", b),
        }
    )
    seam = PatchSeam(
        "ab",
        "a",
        "span_end",
        "b",
        "span_start",
        reverse_b=reverse_curve,
    )
    return geometry, {"ab": seam}


def test_flat_adjacent_patches_are_c1_continuous():
    geometry, seams = make_pair()
    metrics = aircraft_seam_continuity_metrics(geometry, seams)["ab"]

    assert metrics.is_c1
    assert metrics.maximum_along_relative_mismatch < 1.0e-12
    assert metrics.maximum_cross_relative_mismatch < 1.0e-12
    assert metrics.maximum_cross_tangent_angle_deg < 1.0e-6
    assert_aircraft_seams_c1(geometry, seams)


def test_reverse_b_aligns_the_along_seam_tangent_direction():
    geometry, seams = make_pair(reverse_curve=True)
    metrics = aircraft_seam_continuity_metrics(geometry, seams)["ab"]

    assert metrics.is_c1
    assert metrics.maximum_along_relative_mismatch < 1.0e-12


def test_c0_closed_but_kinked_seam_fails_c1_gate():
    geometry, seams = make_pair(z_slope=0.25)
    residuals = aircraft_seam_continuity_residuals(
        {key: patch.surface.points for key, patch in geometry.patches.items()},
        geometry,
        seams,
    )["ab"]
    metrics = aircraft_seam_continuity_metrics(geometry, seams)["ab"]

    assert np.max(np.linalg.norm(residuals["cross"], axis=-1)) > 0.0
    assert metrics.is_c0
    assert not metrics.is_c1
    assert metrics.maximum_cross_tangent_angle_deg > 1.0
    with pytest.raises(ValueError, match="non-C1"):
        assert_aircraft_seams_c1(geometry, seams)


def test_transverse_scales_make_cross_derivatives_comparable():
    a = make_surface(0.0, 1.0)
    b = make_surface(1.0, 3.0)
    geometry = AircraftGeometry(
        {
            "a": SurfacePatch("a", "centerbody", a),
            "b": SurfacePatch("b", "outer_wing", b),
        }
    )
    seam = PatchSeam(
        "ab",
        "a",
        "span_end",
        "b",
        "span_start",
        transverse_scale_a=1.0,
        transverse_scale_b=2.0,
    )
    metrics = aircraft_seam_continuity_metrics(geometry, {"ab": seam})["ab"]
    assert metrics.is_c1


def test_c1_metric_is_evaluated_at_intermediate_morph_fraction():
    geometry_a, seams = make_pair()
    geometry_b, _ = make_pair(z_slope=0.4)
    metrics = morphed_aircraft_seam_continuity_metrics(
        geometry_a, geometry_b, seams, 0.5
    )["ab"]
    assert not metrics.is_c1


def test_c1_penalty_is_finite_and_zero_for_a_smooth_seam():
    geometry, seams = make_pair()
    points = {
        key: patch.surface.points
        for key, patch in geometry.patches.items()
    }
    penalty = seam_continuity_penalty(
        points, geometry, seams, length_scale=2.0
    )
    assert np.isfinite(penalty)
    assert float(penalty) < 1.0e-24


def test_c1_penalty_supports_jax_gradients():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    geometry, seams = make_pair()
    a = jnp.asarray(geometry.patches["a"].surface.points)
    b = jnp.asarray(geometry.patches["b"].surface.points)
    span = jnp.asarray(geometry.patches["b"].surface.span_eta)

    def objective(delta):
        moved_b = b.at[:, :, 2].add(delta * span[:, None])
        return seam_continuity_penalty(
            {"a": a, "b": moved_b},
            geometry,
            seams,
            xp=jnp,
        )

    value = objective(0.2)
    gradient = jax.grad(objective)(0.2)
    assert jnp.isfinite(value)
    assert jnp.isfinite(gradient)
    assert abs(float(gradient)) > 1.0e-8


def geometry_with_points(reference, points):
    patches = {}
    for patch_id, patch in reference.patches.items():
        patches[patch_id] = SurfacePatch(
            patch_id=patch_id,
            role=patch.role,
            surface=SectionedSurface(
                span_eta=patch.surface.span_eta,
                curve_eta=patch.surface.curve_eta,
                points=np.asarray(points[patch_id]),
                name=f"{patch_id}_projected",
            ),
            parent_id=patch.parent_id,
        )
    return AircraftGeometry(patches, name="projected")


def test_tangent_projection_enforces_c1_without_moving_seam_nodes():
    geometry, seams = make_pair(z_slope=0.25)
    original = {
        key: patch.surface.points.copy()
        for key, patch in geometry.patches.items()
    }
    before = aircraft_seam_continuity_metrics(geometry, seams)["ab"]
    assert before.is_c0
    assert not before.is_c1

    projected = constrain_aircraft_seam_tangents(
        original, geometry, seams
    )
    projected_geometry = geometry_with_points(geometry, projected)
    after = aircraft_seam_continuity_metrics(
        projected_geometry, seams
    )["ab"]

    assert after.is_c0
    assert after.is_c1
    assert after.maximum_cross_relative_mismatch < 1.0e-12
    np.testing.assert_array_equal(
        projected["a"][-1, :, :], original["a"][-1, :, :]
    )
    np.testing.assert_array_equal(
        projected["b"][0, :, :], original["b"][0, :, :]
    )
    assert np.max(
        np.linalg.norm(projected["b"] - original["b"], axis=-1)
    ) > 0.0


def test_c1_constrained_morph_projects_c0_and_cross_derivatives():
    geometry_a, seams = make_pair()
    geometry_b, _ = make_pair(z_slope=0.4)
    projected = c1_constrained_morph_points(
        geometry_a, geometry_b, seams, 0.5
    )
    projected_geometry = geometry_with_points(geometry_a, projected)
    metrics = aircraft_seam_continuity_metrics(
        projected_geometry, seams
    )["ab"]
    assert metrics.is_c0
    assert metrics.is_c1


def test_c1_tangent_projection_supports_jax_gradients():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    geometry_a, seams = make_pair()
    geometry_b, _ = make_pair(z_slope=0.4)

    def objective(alpha):
        projected = c1_constrained_morph_points(
            geometry_a, geometry_b, seams, alpha, xp=jnp
        )
        return jnp.sum(projected["b"] ** 2)

    value = objective(0.5)
    gradient = jax.grad(objective)(0.5)
    assert jnp.isfinite(value)
    assert jnp.isfinite(gradient)


def test_tangent_projection_requires_an_interior_sample_row():
    span = np.array([0.0, 1.0])
    curve = np.linspace(0.0, 1.0, 5)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")
    a_points = np.stack((span_mesh, curve_mesh, np.zeros_like(span_mesh)), axis=-1)
    b_points = np.stack((1.0 + span_mesh, curve_mesh, np.zeros_like(span_mesh)), axis=-1)
    geometry = AircraftGeometry(
        {
            "a": SurfacePatch("a", "body", SectionedSurface(span, curve, a_points)),
            "b": SurfacePatch("b", "wing", SectionedSurface(span, curve, b_points)),
        }
    )
    seams = {"ab": PatchSeam("ab", "a", "span_end", "b", "span_start")}
    points = {
        key: patch.surface.points
        for key, patch in geometry.patches.items()
    }
    with pytest.raises(ValueError, match="at least three spanwise samples"):
        constrain_aircraft_seam_tangents(points, geometry, seams)
