import numpy as np
import pytest

from cross_layout_morphing.adapters import make_trim_objective_scalarizer


def test_trim_scalarizer_penalizes_lift_moment_drag_and_control_effort():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    scalarizer = make_trim_objective_scalarizer(
        target_lift_coefficient=0.5,
        target_pitching_moment_coefficient=0.0,
        lift_weight=2.0,
        pitching_moment_weight=3.0,
        induced_drag_weight=0.2,
        control_effort_weight=0.1,
        control_design_indices=(1,),
    )

    def objective(design):
        results = type("Results", (), {
            "CLift": jnp.asarray([[0.4 + 0.1 * design[0]]]),
            "CM": jnp.asarray([[0.03 - 0.2 * design[1]]]),
            "CDrag_induced": jnp.asarray([[0.01 + 0.001 * design[0] ** 2]]),
        })()
        return scalarizer(results, design)

    design = jnp.asarray([0.3, 0.1])
    value = objective(design)
    gradient = jax.grad(objective)(design)
    assert np.isfinite(float(value))
    assert np.all(np.isfinite(np.asarray(gradient)))
    step = 1.e-4
    finite = []
    for index in range(2):
        direction = jnp.zeros((2,)).at[index].set(step)
        finite.append(float((objective(design + direction) - objective(design - direction)) / (2 * step)))
    np.testing.assert_allclose(np.asarray(gradient), np.asarray(finite), rtol=1.e-5, atol=1.e-6)


def test_trim_scalarizer_has_zero_residual_penalty_at_target():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    scalarizer = make_trim_objective_scalarizer(
        target_lift_coefficient=0.5,
        target_pitching_moment_coefficient=0.0,
        lift_weight=2.0,
        pitching_moment_weight=3.0,
    )
    results = type("Results", (), {
        "CLift": jnp.asarray([[0.5]]),
        "CM": jnp.asarray([[0.0]]),
        "CDrag_induced": jnp.asarray([[0.02]]),
    })()
    assert float(scalarizer(results, jnp.asarray([0.4]))) == pytest.approx(0.0)


@pytest.mark.parametrize("kwargs", [
    {"lift_weight": -1.0},
    {"pitching_moment_weight": np.nan},
    {"control_design_indices": (-1,)},
    {"control_design_indices": (1, 1)},
])
def test_trim_scalarizer_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        make_trim_objective_scalarizer(target_lift_coefficient=0.5, **kwargs)
