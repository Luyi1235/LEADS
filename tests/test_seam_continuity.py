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
    morphed_aircraft_seam_continuity_penalty,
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
    assert metrics.maximum_tangent_plane_angle_deg < 1.0e-6
    assert metrics.is_g1
    assert metrics.degenerate_tangent_sample_count == 0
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
    assert metrics.maximum_tangent_plane_angle_deg > 1.0
    assert not metrics.is_g1
    assert metrics.degenerate_tangent_sample_count == 0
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


def test_distributed_fairing_preserves_endpoints_and_closes_midpoint_derivative():
    from cross_layout_morphing.geometry.fairing import endpoint_preserving_faired_morph_points

    a, seams = make_pair()
    b, _ = make_pair(z_slope=0.4)
    for alpha, endpoint in ((0.0, a), (1.0, b)):
        points = endpoint_preserving_faired_morph_points(a, b, seams, alpha, width=0.8)
        for key in endpoint.patch_ids:
            np.testing.assert_array_equal(points[key], endpoint.patches[key].surface.points)
    midpoint = endpoint_preserving_faired_morph_points(a, b, seams, 0.5, width=0.8)
    metrics = aircraft_seam_continuity_metrics(geometry_with_points(a, midpoint), seams)["ab"]
    assert metrics.is_c0 and metrics.is_c1
    assert metrics.maximum_cross_relative_mismatch < 1e-12
    raw = 0.5 * (a.patches["b"].surface.points + b.patches["b"].surface.points)
    moved = np.max(np.abs(midpoint["b"] - raw), axis=(1, 2))
    assert np.count_nonzero(moved > 1e-12) >= 2
    np.testing.assert_array_equal(midpoint["b"][0], raw[0])
    np.testing.assert_array_equal(midpoint["b"][-1], raw[-1])


def test_fairing_partial_strength_scales_residual_and_reversed_edge():
    from cross_layout_morphing.geometry.fairing import fair_aircraft_seam_tangents

    geometry, seams = make_pair(z_slope=0.4, reverse_curve=True)
    points = {key: patch.surface.points for key, patch in geometry.patches.items()}
    before = aircraft_seam_continuity_residuals(points, geometry, seams)["ab"]["cross"]
    after = fair_aircraft_seam_tangents(points, geometry, seams, width=0.8, strength=0.25)
    residual = aircraft_seam_continuity_residuals(after, geometry, seams)["ab"]["cross"]
    np.testing.assert_allclose(residual, 0.75 * before, atol=1e-12)
    with pytest.raises(ValueError, match="two interior samples"):
        fair_aircraft_seam_tangents(points, geometry, seams, width=0.1)


def test_fairing_jax_endpoint_derivatives():
    from cross_layout_morphing.geometry.fairing import endpoint_preserving_faired_morph_points
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    a, seams = make_pair()
    b, _ = make_pair(z_slope=0.4)

    def objective(alpha):
        points = endpoint_preserving_faired_morph_points(a, b, seams, alpha, width=0.8, xp=jnp)
        return jnp.sum(points["b"])

    expected = float(np.sum(b.patches["b"].surface.points - a.patches["b"].surface.points))
    for alpha in (0.0, 1.0):
        np.testing.assert_allclose(float(jax.grad(objective)(alpha)), expected, rtol=1e-5)
    assert np.isfinite(float(jax.jit(jax.grad(objective))(0.4)))


def test_g1_accepts_in_plane_reparameterization_but_c1_does_not():
    geometry, seams = make_pair()
    points = {key: patch.surface.points.copy() for key, patch in geometry.patches.items()}
    span = geometry.patches["b"].surface.span_eta
    points["b"][:, :, 1] += 0.8 * span[:, None]
    metrics = aircraft_seam_continuity_metrics(geometry_with_points(geometry, points), seams)["ab"]
    assert metrics.is_c0 and metrics.is_g1 and not metrics.is_c1
    assert metrics.maximum_tangent_plane_angle_deg < 1e-10


def test_g1_detects_a_real_out_of_plane_kink():
    geometry, seams = make_pair(z_slope=0.4)
    metrics = aircraft_seam_continuity_metrics(geometry, seams)["ab"]
    assert metrics.is_c0 and not metrics.is_g1
    assert metrics.maximum_tangent_plane_angle_deg > 2.0
    assert metrics.degenerate_tangent_sample_count == 0


def test_morph_aware_c1_penalty_supports_gradient_with_respect_to_alpha():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    geometry_a, seams = make_pair()
    geometry_b, _ = make_pair(z_slope=0.4)

    objective = lambda alpha: morphed_aircraft_seam_continuity_penalty(
        geometry_a, geometry_b, seams, alpha, xp=jnp
    )
    value = objective(0.5)
    gradient = jax.grad(objective)(0.5)
    assert jnp.isfinite(value)
    assert jnp.isfinite(gradient)
    assert float(value) > 0.0
    assert abs(float(gradient)) > 1.0e-8
