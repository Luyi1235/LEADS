import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from cross_layout_morphing import canonicalize_layout, make_layout, morph_layouts

jax.config.update("jax_enable_x64", True)


def _pair():
    a = make_layout(
        eta=[0.0, 0.4, 1.0], leading_edge_x=[0.0, 0.3, 1.2],
        leading_edge_z=[0.0, 0.02, 0.1], chord=[5.0, 3.2, 1.1],
        twist=[0.02, 0.0, -0.03], thickness_to_chord=[0.14, 0.12, 0.1], span=28.0,
    )
    b = make_layout(
        eta=[0.0, 0.25, 0.6, 1.0], leading_edge_x=[0.0, 0.7, 1.8, 3.0],
        leading_edge_z=[0.0, 0.04, 0.14, 0.22], chord=[6.0, 4.5, 2.4, 0.8],
        twist=[0.05, 0.02, -0.02, -0.07], thickness_to_chord=[0.16, 0.14, 0.12, 0.09], span=31.0,
    )
    return canonicalize_layout(a, 11), canonicalize_layout(b, 11)


def test_jax_gradient_of_morph_matches_central_finite_difference():
    a, b = _pair()

    def objective(weight):
        layout = morph_layouts(a, b, weight)
        s = layout.sections
        return (
            jnp.sum(s.chord**2)
            + 0.2 * jnp.sum(s.leading_edge_x)
            + 0.1 * jnp.sum(s.twist**2)
            + 0.3 * layout.span
        )

    weight = 0.37
    autodiff = float(jax.grad(objective)(weight))
    step = 1.0e-5
    finite_difference = float((objective(weight + step) - objective(weight - step)) / (2.0 * step))
    np.testing.assert_allclose(autodiff, finite_difference, rtol=2.0e-7, atol=2.0e-7)


def test_jitted_morph_keeps_section_shapes_fixed():
    a, b = _pair()
    compiled = jax.jit(lambda weight: morph_layouts(a, b, weight).sections.chord)
    result = compiled(0.42)
    assert result.shape == (11,)


def test_smoothstep_morph_has_zero_endpoint_derivative():
    a, b = _pair()

    def objective(weight):
        return jnp.sum(morph_layouts(a, b, weight, smoothstep=True).sections.chord)

    np.testing.assert_allclose(float(jax.grad(objective)(0.0)), 0.0, atol=1.0e-12)
    np.testing.assert_allclose(float(jax.grad(objective)(1.0)), 0.0, atol=1.0e-12)
