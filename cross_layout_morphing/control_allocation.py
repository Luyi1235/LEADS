"""Control allocation for well-conditioned cross-layout trim modes.

The selected combination maximizes control authority inside the actuator
subspace whose trim-residual response is orthogonal to flight-alpha response.
This keeps the two columns of the longitudinal trim Jacobian independent.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ControlAllocation:
    """Immutable actuator mix and its linearized trim effectiveness."""

    weights: np.ndarray
    combined_effectiveness: np.ndarray
    determinant: float
    condition_number: float
    authority: float

    def __post_init__(self) -> None:
        weights = np.array(self.weights, dtype=float, copy=True)
        effectiveness = np.array(self.combined_effectiveness, dtype=float, copy=True)
        if weights.ndim != 1 or effectiveness.shape != (2,):
            raise ValueError("Allocation weights and effectiveness have invalid shapes.")
        weights.setflags(write=False)
        effectiveness.setflags(write=False)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "combined_effectiveness", effectiveness)


def allocate_control_authority(
    flight_effectiveness: np.ndarray,
    control_effectiveness: np.ndarray,
    *,
    desired_moment_sign: float = 1.0,
    minimum_authority: float = 1.0e-10,
) -> ControlAllocation:
    """Find a unit-norm control mix maximally independent of flight alpha.

    Parameters
    ----------
    flight_effectiveness
        The two-component trim-residual derivative with respect to flight
        angle of attack: [dR_lift/dalpha, dR_moment/dalpha].
    control_effectiveness
        A (2, n_controls) matrix. Each column is the derivative of the same
        scaled residual vector with respect to one physical actuator.
    desired_moment_sign
        Selects the sign of the combined pitching-moment derivative. Use the
        source-layout elevator sign to keep the command convention consistent
        across a layout transition.
    minimum_authority
        Minimum norm of the available control projection onto the direction
        orthogonal to flight-alpha response.

    Notes
    -----
    The returned unit-norm actuator vector maximizes the control-response
    magnitude subject to flight_effectiveness.T @ control_effectiveness @ w
    being zero. In the two-residual problem this makes the flight and control
    columns orthogonal and maximizes the determinant within that feasible
    actuator subspace. This does not prove nonlinear trim feasibility; the
    resulting mode must still be checked with the native solver and bounds.
    """
    flight = np.asarray(flight_effectiveness, dtype=float)
    controls = np.asarray(control_effectiveness, dtype=float)
    sign = float(desired_moment_sign)
    threshold = float(minimum_authority)

    if flight.shape != (2,):
        raise ValueError("flight_effectiveness must have shape (2,).")
    if controls.ndim != 2 or controls.shape[0] != 2 or controls.shape[1] < 1:
        raise ValueError("control_effectiveness must have shape (2, n_controls).")
    if not np.all(np.isfinite(flight)) or not np.all(np.isfinite(controls)):
        raise ValueError("Effectiveness inputs must contain only finite values.")
    if not np.isfinite(sign) or sign not in (-1.0, 1.0):
        raise ValueError("desired_moment_sign must be either -1.0 or +1.0.")
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("minimum_authority must be finite and positive.")

    flight_norm = float(np.linalg.norm(flight))
    if flight_norm <= threshold:
        raise ValueError("Flight-alpha effectiveness is too small to define a trim direction.")

    # A control mix is admissible only when its residual response is
    # orthogonal to the flight-alpha response:
    #     flight.T @ controls @ weights == 0.
    # The nullspace basis spans all such actuator combinations.
    coupling = controls.T @ flight
    if float(np.linalg.norm(coupling)) <= threshold:
        null_basis = np.eye(controls.shape[1], dtype=float)
    else:
        _, _, right_vectors = np.linalg.svd(
            coupling.reshape(1, -1), full_matrices=True
        )
        null_basis = right_vectors[1:, :].T
    if null_basis.shape[1] == 0:
        raise ValueError(
            "No nonzero actuator combination is orthogonal to flight-alpha response."
        )

    restricted_controls = controls @ null_basis
    _, singular_values, right_vectors = np.linalg.svd(
        restricted_controls, full_matrices=False
    )
    authority = float(singular_values[0]) if singular_values.size else 0.0
    if authority <= threshold:
        raise ValueError(
            "Available control surfaces have negligible authority independent "
            "of flight-alpha response."
        )

    weights = null_basis @ right_vectors[0]
    weights = weights / np.linalg.norm(weights)
    effectiveness = controls @ weights
    if abs(effectiveness[1]) <= threshold:
        raise ValueError(
            "The allocated control direction has negligible pitching-moment authority."
        )
    if abs(float(np.dot(flight, effectiveness))) > 1.0e-8 * flight_norm * max(
        float(np.linalg.norm(effectiveness)), 1.0
    ):
        raise ArithmeticError("Control allocation failed its orthogonality invariant.")
    if np.sign(effectiveness[1]) != sign:
        weights = -weights
        effectiveness = -effectiveness

    jacobian = np.column_stack((flight, effectiveness))
    determinant = float(np.linalg.det(jacobian))
    condition_number = float(np.linalg.cond(jacobian))
    return ControlAllocation(
        weights=weights,
        combined_effectiveness=effectiveness,
        determinant=determinant,
        condition_number=condition_number,
        authority=authority,
    )


__all__ = ["ControlAllocation", "allocate_control_authority"]
