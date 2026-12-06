import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from cross_layout_morphing.geometry.aircraft import (
    AircraftGeometry,
    SurfacePatch,
    morph_aircraft_points,
)
from cross_layout_morphing.geometry.sections import (
    SectionedSurface,
    morph_section_points,
)


def test_jax_gradient_of_linear_morph_matches_analytic_derivative():
    points_a = jnp.zeros((3, 5, 3), dtype=jnp.float32)
    points_b = jnp.arange(45, dtype=jnp.float32).reshape((3, 5, 3)) / 10.0

    def objective(alpha):
        points = morph_section_points(
            points_a, points_b, alpha, xp=jnp
        )
        return jnp.sum(points * points)

    alpha = jnp.asarray(0.37, dtype=jnp.float32)
    gradient = jax.grad(objective)(alpha)
    morphed = alpha * points_b
    expected = jnp.sum(2.0 * morphed * points_b)

    np.testing.assert_allclose(
        np.asarray(gradient), np.asarray(expected), rtol=1.0e-5, atol=1.0e-5
    )


def test_jax_gradient_matches_central_finite_difference():
    points_a = jnp.linspace(-0.2, 0.4, 36).reshape((3, 4, 3))
    points_b = jnp.linspace(0.1, 1.2, 36).reshape((3, 4, 3))

    def objective(alpha):
        points = morph_section_points(
            points_a, points_b, alpha, xp=jnp
        )
        return jnp.sum(jnp.sin(points) + 0.1 * points**2)

    alpha = 0.43
    automatic = jax.grad(objective)(alpha)
    step = 1.0e-3
    finite_difference = (
        objective(alpha + step) - objective(alpha - step)
    ) / (2.0 * step)

    np.testing.assert_allclose(
        np.asarray(automatic),
        np.asarray(finite_difference),
        rtol=2.0e-3,
        atol=2.0e-3,
    )


def make_test_aircraft(offset):
    span = np.linspace(0.0, 1.0, 3)
    curve = np.linspace(0.0, 1.0, 4)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")

    def patch_surface(patch_offset):
        points = np.stack(
            (
                span_mesh + curve_mesh + patch_offset,
                2.0 * span_mesh - curve_mesh,
                curve_mesh - 0.5 * span_mesh,
            ),
            axis=-1,
        )
        return SectionedSurface(span, curve, points)

    return AircraftGeometry(
        {
            "centerbody": SurfacePatch(
                "centerbody", "centerbody", patch_surface(offset)
            ),
            "left_wing": SurfacePatch(
                "left_wing", "wing", patch_surface(2.0 * offset),
                parent_id="centerbody",
            ),
        }
    )


def test_jitted_multi_patch_gradient_matches_central_finite_difference():
    aircraft_a = make_test_aircraft(0.0)
    aircraft_b = make_test_aircraft(0.7)

    def objective(alpha):
        morphed = morph_aircraft_points(
            aircraft_a, aircraft_b, alpha, xp=jnp
        )
        return sum(
            jnp.sum(jnp.sin(points) + 0.05 * points**2)
            for points in morphed.values()
        )

    alpha = 0.41
    automatic = jax.jit(jax.grad(objective))(alpha)
    step = 1.0e-3
    finite_difference = (
        objective(alpha + step) - objective(alpha - step)
    ) / (2.0 * step)

    np.testing.assert_allclose(
        np.asarray(automatic),
        np.asarray(finite_difference),
        rtol=2.0e-3,
        atol=2.0e-3,
    )



def test_jitted_seam_constrained_morph_gradient_matches_finite_difference():
    from cross_layout_morphing.geometry.constraints import (
        seam_constrained_morph_points,
    )
    from cross_layout_morphing.geometry.quality import PatchSeam

    span = np.linspace(0.0, 1.0, 3)
    curve = np.linspace(0.0, 1.0, 4)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")

    def make_aircraft(gap):
        left = np.stack(
            (span_mesh, curve_mesh, np.zeros_like(span_mesh)), axis=-1
        )
        right = np.stack(
            (1.0 + span_mesh + gap, curve_mesh, np.zeros_like(span_mesh)),
            axis=-1,
        )
        return AircraftGeometry(
            {
                "left": SurfacePatch(
                    "left", "wing", SectionedSurface(span, curve, left)
                ),
                "right": SurfacePatch(
                    "right", "wing", SectionedSurface(span, curve, right)
                ),
            }
        )

    aircraft_a = make_aircraft(0.2)
    aircraft_b = make_aircraft(-0.1)
    seams = {
        "joint": PatchSeam(
            "joint", "left", "span_end", "right", "span_start"
        )
    }

    def objective(alpha):
        points = seam_constrained_morph_points(
            aircraft_a, aircraft_b, seams, alpha, xp=jnp
        )
        return sum(jnp.sum(jnp.sin(value) + 0.05 * value**2)
                   for value in points.values())

    alpha = 0.43
    automatic = jax.jit(jax.grad(objective))(alpha)
    step = 1.0e-3
    finite_difference = (
        objective(alpha + step) - objective(alpha - step)
    ) / (2.0 * step)
    np.testing.assert_allclose(
        np.asarray(automatic),
        np.asarray(finite_difference),
        rtol=2.0e-3,
        atol=2.0e-3,
    )



def test_jitted_seam_penalty_gradient_matches_finite_difference():
    from cross_layout_morphing.geometry.constraints import (
        morphed_aircraft_seam_penalty,
    )
    from cross_layout_morphing.geometry.quality import PatchSeam

    span = np.linspace(0.0, 1.0, 3)
    curve = np.linspace(0.0, 1.0, 4)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")

    def make_aircraft(gap):
        left = np.stack(
            (span_mesh, curve_mesh, np.zeros_like(span_mesh)), axis=-1
        )
        right = np.stack(
            (1.0 + span_mesh + gap, curve_mesh, np.zeros_like(span_mesh)),
            axis=-1,
        )
        return AircraftGeometry(
            {
                "left": SurfacePatch(
                    "left", "wing", SectionedSurface(span, curve, left)
                ),
                "right": SurfacePatch(
                    "right", "wing", SectionedSurface(span, curve, right)
                ),
            }
        )

    aircraft_a = make_aircraft(0.2)
    aircraft_b = make_aircraft(-0.1)
    seams = {
        "joint": PatchSeam(
            "joint", "left", "span_end", "right", "span_start"
        )
    }

    def objective(alpha):
        return morphed_aircraft_seam_penalty(
            aircraft_a,
            aircraft_b,
            seams,
            alpha,
            length_scale=2.0,
            xp=jnp,
        )

    alpha = 0.43
    automatic = jax.jit(jax.grad(objective))(alpha)
    step = 1.0e-3
    finite_difference = (
        objective(alpha + step) - objective(alpha - step)
    ) / (2.0 * step)
    np.testing.assert_allclose(
        np.asarray(automatic),
        np.asarray(finite_difference),
        rtol=2.0e-3,
        atol=2.0e-3,
    )



def test_jitted_morphed_vlm_lattice_fields_have_finite_differentiable_gradient():
    from cross_layout_morphing.adapters.sectioned_vlm import (
        sectioned_aircraft_to_vlm_distribution,
    )

    span = np.linspace(0.0, 1.0, 4)
    curve = np.linspace(0.0, 1.0, 5)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")

    def make_aircraft(chord, sweep, twist):
        x = sweep * span_mesh + chord * curve_mesh
        y = span_mesh
        z = twist * curve_mesh * span_mesh
        points = np.stack((x, y, z), axis=-1)
        return AircraftGeometry(
            {
                "wing": SurfacePatch(
                    "wing", "wing", SectionedSurface(span, curve, points)
                )
            }
        )

    aircraft_a = make_aircraft(1.0, 0.1, 0.02)
    aircraft_b = make_aircraft(1.2, 0.2, 0.08)

    def objective(alpha):
        points = morph_aircraft_points(
            aircraft_a, aircraft_b, alpha, xp=jnp
        )
        distribution = sectioned_aircraft_to_vlm_distribution(
            aircraft_a, points, xp=jnp
        )
        return (
            jnp.sum(distribution.XC**2)
            + 0.1 * jnp.sum(distribution.normals**2)
            + 0.01 * jnp.sum(distribution.wing_areas)
        )

    alpha = 0.37
    automatic = jax.jit(jax.grad(objective))(alpha)
    step = 1.0e-3
    finite_difference = (
        objective(alpha + step) - objective(alpha - step)
    ) / (2.0 * step)
    assert np.isfinite(np.asarray(automatic))
    np.testing.assert_allclose(
        np.asarray(automatic),
        np.asarray(finite_difference),
        rtol=3.0e-3,
        atol=3.0e-3,
    )



def test_vlm_builder_keeps_topology_metadata_numpy_for_rcaide_indexing():
    from cross_layout_morphing.adapters.sectioned_vlm import (
        sectioned_aircraft_to_vlm_distribution,
    )

    aircraft = make_test_aircraft(0.0)
    points = {
        patch_id: jnp.asarray(aircraft.patches[patch_id].surface.points)
        for patch_id in aircraft.patch_ids
    }
    distribution = sectioned_aircraft_to_vlm_distribution(
        aircraft, points, xp=jnp
    )
    assert isinstance(distribution.n_sw, np.ndarray)
    assert isinstance(distribution.leading_edge_indices, np.ndarray)
    assert isinstance(distribution.chordwise_breaks, np.ndarray)
    assert isinstance(distribution.XA1, jax.Array)
    assert isinstance(distribution.wing_areas, jax.Array)



def test_jitted_seam_constrained_vlm_objective_has_finite_gradient():
    """Exercise the complete geometry -> seam projection -> VLM field path."""
    from cross_layout_morphing.adapters.sectioned_vlm import (
        sectioned_aircraft_to_vlm_distribution,
    )
    from cross_layout_morphing.geometry.constraints import (
        seam_constrained_morph_points,
    )
    from cross_layout_morphing.geometry.quality import PatchSeam

    span = np.linspace(0.0, 1.0, 4)
    curve = np.linspace(0.0, 1.0, 5)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")

    def make_aircraft(gap, sweep, twist):
        left = np.stack(
            (sweep * span_mesh + curve_mesh,
             span_mesh,
             twist * span_mesh * curve_mesh),
            axis=-1,
        )
        right = np.stack(
            (1.0 + sweep * span_mesh + curve_mesh + gap,
             1.0 + span_mesh,
             twist * span_mesh * curve_mesh),
            axis=-1,
        )
        return AircraftGeometry(
            {
                "left": SurfacePatch(
                    "left", "wing", SectionedSurface(span, curve, left)
                ),
                "right": SurfacePatch(
                    "right", "wing", SectionedSurface(span, curve, right)
                ),
            }
        )

    aircraft_a = make_aircraft(0.04, 0.08, 0.01)
    aircraft_b = make_aircraft(0.01, 0.16, 0.06)
    seams = {
        "center_joint": PatchSeam(
            "center_joint", "left", "span_end", "right", "span_start"
        )
    }

    def objective(alpha):
        points = seam_constrained_morph_points(
            aircraft_a, aircraft_b, seams, alpha, xp=jnp
        )
        lattice = sectioned_aircraft_to_vlm_distribution(
            aircraft_a, points, xp=jnp
        )
        return (
            jnp.sum(lattice.XC**2)
            + 0.2 * jnp.sum(lattice.normals**2)
            + 0.01 * jnp.sum(lattice.wing_areas)
        )

    alpha = 0.39
    automatic = jax.jit(jax.grad(objective))(alpha)
    step = 1.0e-3
    finite_difference = (
        objective(alpha + step) - objective(alpha - step)
    ) / (2.0 * step)
    assert np.isfinite(np.asarray(automatic))
    np.testing.assert_allclose(
        np.asarray(automatic),
        np.asarray(finite_difference),
        rtol=4.0e-3,
        atol=4.0e-3,
    )

    points = seam_constrained_morph_points(
        aircraft_a, aircraft_b, seams, alpha
    )
    np.testing.assert_allclose(
        points["left"][-1],
        points["right"][0],
        rtol=0.0,
        atol=1.0e-14,
    )


def test_jitted_c1_seam_penalty_gradient_matches_finite_difference():
    from cross_layout_morphing.geometry.quality import PatchSeam
    from cross_layout_morphing.geometry.tangents import (
        morphed_aircraft_seam_tangent_penalty,
    )

    span = np.linspace(0.0, 1.0, 3)
    curve = np.linspace(0.0, 1.0, 4)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")

    def make_aircraft(left_slope, right_slope):
        left = np.stack(
            (
                left_slope * span_mesh,
                curve_mesh,
                np.zeros_like(span_mesh),
            ),
            axis=-1,
        )
        right = np.stack(
            (
                1.0 + right_slope * span_mesh,
                curve_mesh,
                np.zeros_like(span_mesh),
            ),
            axis=-1,
        )
        return AircraftGeometry({
            "left": SurfacePatch(
                "left", "wing", SectionedSurface(span, curve, left)
            ),
            "right": SurfacePatch(
                "right", "wing", SectionedSurface(span, curve, right)
            ),
        })

    aircraft_a = make_aircraft(1.0, 2.0)
    aircraft_b = make_aircraft(2.0, 1.0)
    seams = {
        "joint": PatchSeam(
            "joint", "left", "span_end", "right", "span_start"
        )
    }

    def objective(alpha):
        return morphed_aircraft_seam_tangent_penalty(
            aircraft_a,
            aircraft_b,
            seams,
            alpha,
            length_scale=1.5,
            xp=jnp,
        )

    alpha = 0.37
    automatic = jax.jit(jax.grad(objective))(alpha)
    step = 1.0e-3
    finite_difference = (
        objective(alpha + step) - objective(alpha - step)
    ) / (2.0 * step)
    assert np.isfinite(np.asarray(automatic))
    np.testing.assert_allclose(
        np.asarray(automatic),
        np.asarray(finite_difference),
        rtol=2.0e-3,
        atol=2.0e-3,
    )


def test_jitted_c1_projected_morph_gradient_matches_finite_difference():
    from cross_layout_morphing.geometry.constraints import (
        seam_c1_constrained_morph_points,
    )
    from cross_layout_morphing.geometry.quality import PatchSeam

    span = np.linspace(0.0, 1.0, 4)
    curve = np.linspace(0.0, 1.0, 4)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")

    def make_aircraft(left_slope, right_slope):
        left = np.stack(
            (
                left_slope * span_mesh,
                curve_mesh,
                np.zeros_like(span_mesh),
            ),
            axis=-1,
        )
        right = np.stack(
            (
                1.0 + right_slope * span_mesh,
                curve_mesh,
                np.zeros_like(span_mesh),
            ),
            axis=-1,
        )
        return AircraftGeometry({
            "left": SurfacePatch(
                "left", "wing", SectionedSurface(span, curve, left)
            ),
            "right": SurfacePatch(
                "right", "wing", SectionedSurface(span, curve, right)
            ),
        })

    aircraft_a = make_aircraft(1.0, 2.0)
    aircraft_b = make_aircraft(2.0, 1.0)
    seams = {
        "joint": PatchSeam(
            "joint", "left", "span_end", "right", "span_start"
        )
    }

    def objective(alpha):
        projected = seam_c1_constrained_morph_points(
            aircraft_a, aircraft_b, seams, alpha, xp=jnp
        )
        return sum(jnp.sum(values * values) for values in projected.values())

    alpha = 0.37
    automatic = jax.jit(jax.grad(objective))(alpha)
    step = 1.0e-3
    finite_difference = (
        objective(alpha + step) - objective(alpha - step)
    ) / (2.0 * step)
    assert np.isfinite(np.asarray(automatic))
    np.testing.assert_allclose(
        np.asarray(automatic),
        np.asarray(finite_difference),
        rtol=3.0e-3,
        atol=3.0e-3,
    )
