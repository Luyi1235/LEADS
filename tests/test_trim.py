import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from cross_layout_morphing.trim import solve_trim


def trim_residual(controls, morph_fraction):
    alpha, elevator = controls
    return jnp.asarray([
        alpha + 2.0 * elevator - (0.3 + 0.1 * morph_fraction),
        0.5 * alpha - elevator - 0.05 * morph_fraction,
    ])


def analytic_trim(morph_fraction):
    # Solve the two linear equilibrium equations independently.
    matrix = np.asarray([[1.0, 2.0], [0.5, -1.0]])
    rhs = np.asarray([
        0.3 + 0.1 * morph_fraction,
        0.05 * morph_fraction,
    ])
    return np.linalg.solve(matrix, rhs)


def test_implicit_trim_solves_force_and_moment_residuals():
    result = solve_trim(
        trim_residual,
        jnp.asarray([0.0, 0.0]),
        jnp.asarray(0.4),
        tolerance=1.0e-11,
    )
    np.testing.assert_allclose(
        np.asarray(result.controls),
        analytic_trim(0.4),
        rtol=1.0e-9,
        atol=1.0e-10,
    )
    assert float(result.residual_norm) < 1.0e-10
    assert bool(result.converged)


def test_implicit_trim_gradient_matches_central_finite_difference():
    def objective(morph_fraction):
        result = solve_trim(
            trim_residual,
            jnp.asarray([0.0, 0.0]),
            morph_fraction,
            tolerance=1.0e-11,
        )
        return result.controls[0] ** 2 + 0.7 * result.controls[1] ** 2

    morph_fraction = jnp.asarray(0.43)
    automatic = jax.jit(jax.grad(objective))(morph_fraction)
    step = 1.0e-4
    finite_difference = (
        objective(morph_fraction + step)
        - objective(morph_fraction - step)
    ) / (2.0 * step)
    np.testing.assert_allclose(
        np.asarray(automatic),
        np.asarray(finite_difference),
        rtol=2.0e-7,
        atol=2.0e-9,
    )


def test_implicit_trim_reports_nonconvergence_for_unreachable_root():
    def singular_residual(controls):
        return jnp.asarray([1.0, 1.0])

    result = solve_trim(
        singular_residual,
        jnp.asarray([0.0, 0.0]),
        max_iterations=3,
        maximum_step_norm=0.1,
    )
    assert not bool(result.converged)
    assert np.all(np.isfinite(np.asarray(result.controls)))


def test_trim_rejects_non_square_residual():
    with pytest.raises(ValueError, match="same shape"):
        solve_trim(
            lambda controls: jnp.asarray([controls[0]]),
            jnp.asarray([0.0, 0.0]),
        )


def test_trim_backtracking_handles_nonlinear_response_from_poor_initial_guess():
    def nonlinear_residual(controls):
        alpha, elevator = controls
        return jnp.asarray([
            alpha**2 - 1.0,
            elevator + 0.25 * alpha - 0.5,
        ])

    result = solve_trim(
        nonlinear_residual,
        jnp.asarray([0.1, 4.0]),
        max_iterations=100,
        tolerance=1.0e-10,
        damping=1.0e-8,
        maximum_step_norm=0.5,
    )
    assert bool(result.converged)
    np.testing.assert_allclose(
        np.asarray(result.controls),
        np.asarray([1.0, 0.25]),
        rtol=1.0e-8,
        atol=1.0e-9,
    )


def test_neutral_point_and_static_margin_reference_cg_are_consistent():
    from cross_layout_morphing.trim import (
        center_of_gravity_x_for_static_margin,
        estimate_neutral_point_x,
    )

    neutral_point = estimate_neutral_point_x(
        center_of_gravity_x=27.0,
        reference_chord=6.12,
        lift_curve_slope=5.2,
        pitching_moment_slope=8.8,
    )
    np.testing.assert_allclose(neutral_point, 16.643076923076922)
    target_cg = center_of_gravity_x_for_static_margin(
        neutral_point,
        mean_aerodynamic_chord=20.06,
        static_margin_fraction=0.05,
    )
    np.testing.assert_allclose(target_cg, neutral_point - 1.003)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"center_of_gravity_x": 0.0, "reference_chord": 0.0, "lift_curve_slope": 1.0, "pitching_moment_slope": 0.0},
        {"center_of_gravity_x": 0.0, "reference_chord": 1.0, "lift_curve_slope": 0.0, "pitching_moment_slope": 0.0},
        {"center_of_gravity_x": np.nan, "reference_chord": 1.0, "lift_curve_slope": 1.0, "pitching_moment_slope": 0.0},
    ],
)
def test_neutral_point_estimator_rejects_invalid_inputs(kwargs):
    from cross_layout_morphing.trim import estimate_neutral_point_x

    with pytest.raises(ValueError):
        estimate_neutral_point_x(**kwargs)


def test_static_margin_cg_helper_rejects_invalid_margin():
    from cross_layout_morphing.trim import center_of_gravity_x_for_static_margin

    with pytest.raises(ValueError, match="static_margin_fraction"):
        center_of_gravity_x_for_static_margin(10.0, 4.0, 1.0)
