import types
import numpy as np
import pytest

from cross_layout_morphing.adapters.activation_aware_vlm import (
    activate_vlm_influence_matrix, activate_vlm_linear_system,
    activate_vlm_rhs, make_activation_aware_vlm_solver,
    panel_activation_from_patch_weights,
    strip_activation_from_panel_weights,
)
from cross_layout_morphing.adapters.sectioned_vlm import VLMDistribution


def compute_wing_induced_velocity(VD, mach, compute_EW=False, delta=None, phi=None):
    matrix = np.array([[[4., 1.], [2., 5.]]])
    return matrix, None, None, matrix.copy()


def compute_RHS_matrix(VD):
    return types.SimpleNamespace(RHS=np.array([[1., 2.]]))


def fake_vlm(conditions, settings, geometry, VD=None):
    matrix, _, _, _ = compute_wing_induced_velocity(
        VD, np.array([[.3]]), compute_EW=True, delta=np.zeros((1, 2))
    )
    rhs = compute_RHS_matrix(VD).RHS
    gamma = np.linalg.solve(matrix[0], rhs[0])
    return gamma, VD["exposed_leading_edge_flag"]


def test_all_active_system_is_exact_native_system():
    matrix = np.array([[4., 1.], [2., 5.]])
    rhs = np.array([[1., 2.]])
    weighted_matrix, weighted_rhs = activate_vlm_linear_system(matrix, rhs, np.ones(2))
    np.testing.assert_array_equal(weighted_matrix, matrix)
    np.testing.assert_array_equal(weighted_rhs, rhs)


def test_inactive_panels_have_exactly_zero_circulation_and_reduced_solution():
    matrix = np.array([[5., 1., 2., .5], [2., 6., 1., .2],
                       [1., 3., 7., 1.], [.5, 1., 2., 8.]])
    rhs = np.array([[1., 2., 3., 4.]])
    activation = np.array([1., 0., 1., 0.])
    effective, effective_rhs = activate_vlm_linear_system(matrix, rhs, activation)
    gamma = np.linalg.solve(effective, effective_rhs.T).T
    active = np.array([0, 2])
    reduced = np.linalg.solve(matrix[np.ix_(active, active)], rhs[:, active].T).T
    np.testing.assert_allclose(gamma[:, active], reduced, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(gamma[:, [1, 3]], 0.0)


def test_all_inactive_system_returns_zero_circulation():
    matrix = np.array([[3., 1.], [2., 4.]])
    rhs = np.array([[5., 6.]])
    effective, effective_rhs = activate_vlm_linear_system(matrix, rhs, np.zeros(2))
    gamma = np.linalg.solve(effective, effective_rhs.T).T
    np.testing.assert_array_equal(gamma, np.zeros_like(gamma))


def test_partial_activation_is_smooth_and_jax_differentiable():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    matrix = jnp.array([[4., 1., .5], [2., 5., 1.], [.5, 1., 3.]])
    rhs = jnp.array([[1., 2., 3.]])
    def objective(weight):
        activation = jnp.array([1., weight, .7])
        effective, effective_rhs = activate_vlm_linear_system(matrix, rhs, activation, xp=jnp)
        gamma = jnp.linalg.solve(effective, effective_rhs.T).T
        return jnp.sum(gamma * gamma)
    value, step = .43, 1.e-5
    automatic = float(jax.grad(objective)(value))
    finite = (float(objective(value + step)) - float(objective(value - step))) / (2 * step)
    assert np.isfinite(automatic)
    np.testing.assert_allclose(automatic, finite, rtol=2.e-5, atol=2.e-5)


def test_panel_weights_expand_in_patch_order():
    distribution = VLMDistribution(n_w=2, n_cp=10, n_sw=np.array([[2, 3]]),
                                   n_cw=np.array([[2, 2]]), XC=np.zeros((1, 10)))
    weights = panel_activation_from_patch_weights(
        distribution, ("left", "right"), {"left": .25, "right": .8}
    )
    np.testing.assert_allclose(weights, [.25] * 4 + [.8] * 6)


def test_panel_weights_reject_mismatched_declared_patch_order():
    distribution = VLMDistribution(
        n_w=2, n_cp=4, n_sw=np.array([[1, 1]]),
        n_cw=np.array([[2, 2]]), XC=np.zeros((1, 4)),
        patch_ids=("right", "left"),
    )
    with pytest.raises(ValueError, match="declared patch order"):
        panel_activation_from_patch_weights(
            distribution, ("left", "right"), {"left": .2, "right": .8}
        )


def test_panel_weights_reject_missing_patch_and_bad_scalar():
    distribution = VLMDistribution(n_w=1, n_cp=2, n_sw=np.array([[1]]),
                                   n_cw=np.array([[2]]), XC=np.zeros((1, 2)))
    with pytest.raises(ValueError, match="exactly"):
        panel_activation_from_patch_weights(distribution, ("wing",), {})
    with pytest.raises(ValueError, match="scalar"):
        panel_activation_from_patch_weights(distribution, ("wing",),
                                             {"wing": np.array([.5, .6])})


def test_rhs_activation_broadcasts_over_case_axis():
    rhs = np.arange(12., dtype=float).reshape(2, 3, 2)
    weighted = activate_vlm_rhs(rhs, np.array([1., .5, 0.]))
    np.testing.assert_allclose(weighted, rhs * np.array([1., .5, 0.])[None, :, None])


def test_strip_activation_reduces_uniform_panel_weights_to_span_strips():
    distribution = VLMDistribution(
        n_w=2, n_cp=10, n_sw=np.array([[2, 3]]),
        n_cw=np.array([[2, 2]]), XC=np.zeros((1, 10)),
        patch_ids=("left", "right"),
    )
    weights = np.array([.2] * 4 + [.7] * 6)
    strips = strip_activation_from_panel_weights(distribution, weights)
    np.testing.assert_allclose(strips, [.2, .2, .7, .7, .7])


def test_strip_activation_rejects_chordwise_inconsistency():
    distribution = VLMDistribution(
        n_w=1, n_cp=4, n_sw=np.array([[2]]),
        n_cw=np.array([[2]]), XC=np.zeros((1, 4)),
    )
    with pytest.raises(ValueError, match="uniform weight"):
        strip_activation_from_panel_weights(distribution, np.array([1., .5, 0., 0.]))


def test_native_vlm_wrapper_uses_private_globals_and_fades_leading_edge_suction():
    original_matrix_builder = compute_wing_induced_velocity
    original_rhs_builder = compute_RHS_matrix
    solver = make_activation_aware_vlm_solver(fake_vlm)
    distribution = {
        "panel_activation": np.array([1., 0.]),
        "n_w": 2, "n_cp": 2, "n_sw": np.array([[1, 1]]),
        "n_cw": np.array([[1, 1]]), "XC": np.zeros((1, 2)),
        "exposed_leading_edge_flag": np.array([[1., 1.]]),
    }
    gamma, leading_edge_flag = solver(None, None, None, VD=distribution)
    np.testing.assert_allclose(gamma, np.array([.25, 0.]))
    np.testing.assert_array_equal(leading_edge_flag, np.array([[1., 0.]]))
    np.testing.assert_array_equal(distribution["exposed_leading_edge_flag"], np.array([[1., 1.]]))
    assert compute_wing_induced_velocity is original_matrix_builder
    assert compute_RHS_matrix is original_rhs_builder


def test_invalid_diagonal_rejected_only_for_deactivated_panels():
    matrix = np.array([[0., 1.], [1., 2.]])
    activate_vlm_influence_matrix(matrix, np.ones(2))
    with pytest.raises(ValueError, match="nonzero diagonal"):
        activate_vlm_influence_matrix(matrix, np.array([0., 1.]))



def fake_vlm_with_jax_angle(conditions, settings, geometry, VD=None):
    del settings, geometry
    matrix, _, _, _ = compute_wing_induced_velocity(
        VD, np.array([[.3]]), compute_EW=True, delta=np.zeros((1, 2))
    )
    rhs = compute_RHS_matrix(VD).RHS
    del matrix, rhs
    alpha = conditions.aerodynamics.angles.alpha
    return np.sin(alpha) + np.cos(alpha) * np.ones_like(alpha)


def test_activation_aware_private_numpy_dispatch_supports_jax_flight_angle():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from types import SimpleNamespace

    solver = make_activation_aware_vlm_solver(fake_vlm_with_jax_angle)
    distribution = {
        "panel_activation": jnp.array([1., .7]),
        "n_w": 2, "n_cp": 2, "n_sw": np.array([[1, 1]]),
        "n_cw": np.array([[1, 1]]), "XC": jnp.zeros((1, 2)),
        "exposed_leading_edge_flag": np.array([[1., 1.]]),
    }
    settings = SimpleNamespace(use_VORLAX_matrix_calculation=False)

    def value(alpha):
        conditions = SimpleNamespace(
            aerodynamics=SimpleNamespace(
                angles=SimpleNamespace(alpha=jnp.reshape(alpha, (1, 1)))
            )
        )
        return jnp.sum(solver(conditions, settings, None, VD=distribution))

    angle = jnp.asarray(.23)
    automatic = jax.grad(value)(angle)
    expected = jnp.cos(angle) - jnp.sin(angle)
    np.testing.assert_allclose(np.asarray(automatic), np.asarray(expected), rtol=1.e-12, atol=1.e-12)
