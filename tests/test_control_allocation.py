import numpy as np
import pytest

from cross_layout_morphing.control_allocation import allocate_control_authority


def test_allocation_maximizes_independence_from_flight_alpha():
    flight = np.array([0.8, -0.12])
    controls = np.array([
        [0.35, -0.2, 0.1],
        [0.01, 0.08, -0.04],
    ])
    allocation = allocate_control_authority(
        flight,
        controls,
        desired_moment_sign=-1.0,
    )

    np.testing.assert_allclose(np.linalg.norm(allocation.weights), 1.0, atol=1e-12)
    np.testing.assert_allclose(
        np.dot(flight, allocation.combined_effectiveness),
        0.0,
        atol=1e-12,
    )
    assert allocation.combined_effectiveness[1] < 0.0
    assert allocation.authority > 0.0

    # Random unit commands in the same admissible nullspace cannot produce
    # a larger determinant than the leading singular direction.
    rng = np.random.default_rng(7)
    coupling = controls.T @ flight
    for _ in range(100):
        candidate = rng.normal(size=3)
        candidate -= coupling * (
            np.dot(coupling, candidate) / np.dot(coupling, coupling)
        )
        candidate /= np.linalg.norm(candidate)
        determinant = abs(
            np.linalg.det(np.column_stack((flight, controls @ candidate)))
        )
        assert determinant <= abs(allocation.determinant) + 1e-12


def test_allocation_rejects_rank_deficient_control_set():
    flight = np.array([1.0, 0.0])
    controls = np.array([[0.2, -0.1], [0.0, 0.0]])
    with pytest.raises(ValueError, match="independent"):
        allocate_control_authority(flight, controls)


def test_allocation_rejects_invalid_shapes_and_nonfinite_values():
    with pytest.raises(ValueError, match="shape"):
        allocate_control_authority(np.ones(3), np.ones((2, 2)))
    with pytest.raises(ValueError, match="finite"):
        allocate_control_authority(np.array([1.0, np.nan]), np.ones((2, 2)))
    with pytest.raises(ValueError, match="desired_moment_sign"):
        allocate_control_authority(np.ones(2), np.ones((2, 2)), desired_moment_sign=0.0)

    
def test_control_effectiveness_schedule_interpolates_inside_sampled_envelope():
    from cross_layout_morphing.control_allocation import ControlEffectivenessSchedule

    schedule = ControlEffectivenessSchedule(
        state_names=("mach",),
        control_names=("elevator", "flap"),
        sample_states=np.array([[0.5], [0.9]]),
        effectiveness=np.array([
            [[1.0, 0.0], [0.0, 2.0]],
            [[3.0, 0.0], [0.0, 4.0]],
        ]),
        neighbors=2,
    )
    np.testing.assert_allclose(schedule.evaluate({"mach": 0.5}), [[1.0, 0.0], [0.0, 2.0]])
    np.testing.assert_allclose(schedule.evaluate([0.7]), [[2.0, 0.0], [0.0, 3.0]])
    with pytest.raises(ValueError, match="outside the sampled"):
        schedule.evaluate([1.0])
    with pytest.raises(ValueError, match="missing schedule features"):
        schedule.evaluate({"alpha_rad": 0.02})


def test_control_effectiveness_schedule_validates_shapes_and_duplicate_names():
    from cross_layout_morphing.control_allocation import ControlEffectivenessSchedule

    with pytest.raises(ValueError, match="unique"):
        ControlEffectivenessSchedule(
            state_names=("mach", "mach"),
            control_names=("elevator",),
            sample_states=np.zeros((2, 2)),
            effectiveness=np.ones((2, 1, 1)),
        )
    with pytest.raises(ValueError, match="shape"):
        ControlEffectivenessSchedule(
            state_names=("mach",),
            control_names=("elevator",),
            sample_states=np.zeros((2, 1)),
            effectiveness=np.ones((2, 2)),
        )


def test_central_difference_control_effectiveness_matches_analytic_jacobian():
    from cross_layout_morphing.control_allocation import estimate_control_effectiveness

    def residual(commands):
        elevator, flap = commands
        return np.array([elevator**2 + 2.0 * flap, 3.0 * elevator - flap])

    reference = np.array([0.2, -0.1])
    jacobian = estimate_control_effectiveness(residual, reference, step=1.0e-4)
    np.testing.assert_allclose(jacobian, [[0.4, 2.0], [3.0, -1.0]], rtol=1.0e-8, atol=1.0e-9)


def test_bounded_control_allocator_reports_saturation_and_residual():
    from cross_layout_morphing.control_allocation import allocate_control_commands

    result = allocate_control_commands(
        np.eye(2),
        np.array([0.8, -0.6]),
        control_names=("elevator", "flap"),
        lower_bounds=np.array([-0.5, -0.5]),
        upper_bounds=np.array([0.5, 0.5]),
        regularization=0.0,
    )
    assert result.success
    np.testing.assert_allclose(result.commands, [0.5, -0.5], atol=1.0e-8)
    np.testing.assert_allclose(result.achieved_residual, [0.5, -0.5], atol=1.0e-8)
    assert result.saturated_controls == ("elevator", "flap")
    assert result.weighted_residual_norm == pytest.approx(np.sqrt(0.1))


def test_scheduled_control_allocation_uses_state_specific_matrix():
    from cross_layout_morphing.control_allocation import (
        ControlEffectivenessSchedule,
        allocate_scheduled_controls,
    )

    schedule = ControlEffectivenessSchedule(
        state_names=("layout_fraction", "mach"),
        control_names=("elevator", "flap"),
        sample_states=np.array([[0.0, 0.5], [1.0, 0.9]]),
        effectiveness=np.array([
            [[1.0, 0.0], [0.0, 1.0]],
            [[2.0, 0.0], [0.0, 2.0]],
        ]),
        state_scales=np.array([1.0, 0.4]),
        neighbors=2,
    )
    result = allocate_scheduled_controls(
        schedule,
        {"layout_fraction": 0.5, "mach": 0.7},
        [0.2, -0.1],
        lower_bounds=[-0.3, -0.3],
        upper_bounds=[0.3, 0.3],
        regularization=0.0,
    )
    np.testing.assert_allclose(result.effectiveness, [[1.5, 0.0], [0.0, 1.5]])
    np.testing.assert_allclose(result.allocation.commands, [0.2 / 1.5, -0.1 / 1.5])
