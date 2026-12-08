"""Control allocation for well-conditioned cross-layout trim modes.

The selected combination maximizes the trim-Jacobian determinant for a
unit-norm actuator command. In the two-equation longitudinal trim problem,
this makes the combined control-effect vector orthogonal to the flight-alpha
effect vector in scaled residual space.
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
    For a unit actuator vector w, the determinant of the two-column trim
    Jacobian is det([flight_effectiveness, control_effectiveness @ w]).
    Its absolute maximum is attained by the normalized projection returned
    here. This does not prove nonlinear trim feasibility; the resulting mode
    must still be checked with the native solver and actuator bounds.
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

    perpendicular = np.array([-flight[1], flight[0]], dtype=float) / flight_norm
    projected_controls = controls.T @ perpendicular
    authority = float(np.linalg.norm(projected_controls))
    if authority <= threshold:
        raise ValueError(
            "Available control surfaces cannot generate a residual direction "
            "independent of flight-alpha response."
        )

    weights = projected_controls / authority
    effectiveness = controls @ weights
    if abs(effectiveness[1]) <= threshold:
        raise ValueError(
            "The allocated control direction has negligible pitching-moment authority."
        )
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
