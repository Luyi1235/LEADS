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
