import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from cross_layout_morphing.geometry.sections import morph_section_points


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
