"""Control allocation for well-conditioned cross-layout trim modes.

The selected combination maximizes control authority inside the actuator
subspace whose trim-residual response is orthogonal to flight-alpha response.
This keeps the two columns of the longitudinal trim Jacobian independent.
"""
from __future__ import annotations

from collections.abc import Mapping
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



@dataclass(frozen=True)
class ControlCommandAllocation:
    """Bounded least-squares actuator commands for a requested residual change."""

    commands: np.ndarray
    achieved_residual: np.ndarray
    residual: np.ndarray
    weighted_residual_norm: float
    saturated_controls: tuple[str, ...]
    success: bool
    optimality: float

    def __post_init__(self) -> None:
        for name in ("commands", "achieved_residual", "residual"):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            if value.ndim != 1 or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be a finite one-dimensional array.")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if not np.isfinite(self.weighted_residual_norm) or self.weighted_residual_norm < 0.0:
            raise ValueError("weighted_residual_norm must be finite and non-negative.")
        if not np.isfinite(self.optimality) or self.optimality < 0.0:
            raise ValueError("optimality must be finite and non-negative.")
        object.__setattr__(self, "saturated_controls", tuple(self.saturated_controls))


@dataclass(frozen=True)
class ControlEffectivenessSchedule:
    """State-indexed control-effectiveness matrices with bounded interpolation.

    sample_states has shape (n_samples, n_state_features) and effectiveness
    has shape (n_samples, n_residuals, n_controls). Features may include layout
    fraction, Mach, angle of attack and normalized CG position. Interpolation
    is restricted to the sampled axis-aligned envelope; extrapolation is refused.
    """

    state_names: tuple[str, ...]
    control_names: tuple[str, ...]
    sample_states: np.ndarray
    effectiveness: np.ndarray
    state_scales: np.ndarray | None = None
    neighbors: int = 8
    power: float = 2.0
    max_normalized_distance: float | None = None

    def __post_init__(self) -> None:
        state_names = tuple(self.state_names)
        control_names = tuple(self.control_names)
        if not state_names or any(not isinstance(name, str) or not name.strip() for name in state_names):
            raise ValueError("state_names must contain non-empty strings.")
        if not control_names or any(not isinstance(name, str) or not name.strip() for name in control_names):
            raise ValueError("control_names must contain non-empty strings.")
        if len(set(state_names)) != len(state_names) or len(set(control_names)) != len(control_names):
            raise ValueError("State and control names must be unique.")
        states = np.array(self.sample_states, dtype=float, copy=True)
        matrices = np.array(self.effectiveness, dtype=float, copy=True)
        if states.ndim != 2 or states.shape[1] != len(state_names) or states.shape[0] < 1:
            raise ValueError("sample_states must have shape (n_samples, n_state_features).")
        if matrices.ndim != 3 or matrices.shape[0] != states.shape[0] or matrices.shape[2] != len(control_names) or matrices.shape[1] < 1:
            raise ValueError("effectiveness must have shape (n_samples, n_residuals, n_controls).")
        if not np.all(np.isfinite(states)) or not np.all(np.isfinite(matrices)):
            raise ValueError("Schedule samples and effectiveness matrices must be finite.")
        if isinstance(self.neighbors, bool) or int(self.neighbors) != self.neighbors or self.neighbors < 1:
            raise ValueError("neighbors must be a positive integer.")
        power = float(self.power)
        if not np.isfinite(power) or power <= 0.0:
            raise ValueError("power must be finite and positive.")
        if self.state_scales is None:
            scales = np.ptp(states, axis=0)
            scales = np.where(scales > 1.0e-12, scales, 1.0)
        else:
            scales = np.array(self.state_scales, dtype=float, copy=True)
        if scales.shape != (len(state_names),) or not np.all(np.isfinite(scales)) or np.any(scales <= 0.0):
            raise ValueError("state_scales must be finite, positive and match state_names.")
        max_distance = self.max_normalized_distance
        if max_distance is not None and (not np.isfinite(max_distance) or max_distance <= 0.0):
            raise ValueError("max_normalized_distance must be finite and positive or None.")
        for value in (states, matrices, scales):
            value.setflags(write=False)
        object.__setattr__(self, "state_names", state_names)
        object.__setattr__(self, "control_names", control_names)
        object.__setattr__(self, "sample_states", states)
        object.__setattr__(self, "effectiveness", matrices)
        object.__setattr__(self, "state_scales", scales)
        object.__setattr__(self, "neighbors", min(int(self.neighbors), states.shape[0]))
        object.__setattr__(self, "power", power)
        if max_distance is not None:
            object.__setattr__(self, "max_normalized_distance", float(max_distance))

    def _state_vector(self, state: Any) -> np.ndarray:
        if isinstance(state, Mapping):
            missing = [name for name in self.state_names if name not in state]
            if missing:
                raise ValueError(f"State is missing schedule features: {missing}.")
            vector = np.asarray([state[name] for name in self.state_names], dtype=float)
        else:
            vector = np.asarray(state, dtype=float)
        if vector.shape != (len(self.state_names),) or not np.all(np.isfinite(vector)):
            raise ValueError(f"state must be a finite vector with shape ({len(self.state_names)},).")
        lower = np.min(self.sample_states, axis=0)
        upper = np.max(self.sample_states, axis=0)
        tolerance = 1.0e-10 * np.maximum(self.state_scales, 1.0)
        if np.any(vector < lower - tolerance) or np.any(vector > upper + tolerance):
            raise ValueError("Requested flight state lies outside the sampled schedule envelope.")
        return vector

    def evaluate_with_diagnostics(self, state: Any) -> tuple[np.ndarray, dict[str, Any]]:
        """Interpolate the local Jacobian and report sample support/authority.

        The diagnostics expose interpolation locality and matrix rank so a
        downstream trim solver can reject weakly supported or ill-conditioned
        control schedules rather than treating every interpolant as trustworthy.
        """
        vector = self._state_vector(state)
        distances = np.linalg.norm((self.sample_states - vector) / self.state_scales, axis=1)
        exact = np.flatnonzero(distances <= 1.0e-12)
        if exact.size:
            indices = np.asarray([int(exact[0])], dtype=int)
            weights = np.asarray([1.0])
        else:
            indices = np.argpartition(distances, self.neighbors - 1)[:self.neighbors]
            local_distances = distances[indices]
            nearest = float(np.min(local_distances))
            if self.max_normalized_distance is not None and nearest > self.max_normalized_distance:
                raise ValueError("Requested flight state is too far from the sampled schedule.")
            weights = np.power(np.maximum(local_distances, 1.0e-15), -self.power)
            weights /= np.sum(weights)

        matrix = np.einsum("i,ijk->jk", weights, self.effectiveness[indices])
        singular_values = np.linalg.svd(matrix, compute_uv=False)
        tolerance = (
            np.finfo(float).eps * max(matrix.shape) * singular_values[0]
            if singular_values.size else 0.0
        )
        rank = int(np.count_nonzero(singular_values > tolerance))
        condition = (
            float(singular_values[0] / singular_values[-1])
            if singular_values.size and singular_values[-1] > tolerance
            else float("inf")
        )
        diagnostics = {
            "sample_indices": tuple(int(index) for index in indices),
            "interpolation_weights": tuple(float(weight) for weight in weights),
            "nearest_normalized_distance": float(np.min(distances)),
            "effective_sample_size": float(1.0 / np.sum(weights**2)),
            "exact_sample_match": bool(exact.size),
            "singular_values": tuple(float(value) for value in singular_values),
            "rank": rank,
            "condition_number": condition,
        }
        return matrix, diagnostics

    def evaluate(self, state: Any) -> np.ndarray:
        """Interpolate the local residual/control Jacobian at one flight state."""
        matrix, _ = self.evaluate_with_diagnostics(state)
        return matrix


@dataclass(frozen=True)
class ScheduledControlAllocation:
    """Interpolated effectiveness and bounded control solution at one state."""

    state: np.ndarray
    effectiveness: np.ndarray
    allocation: ControlCommandAllocation

    def __post_init__(self) -> None:
        state = np.array(self.state, dtype=float, copy=True)
        effectiveness = np.array(self.effectiveness, dtype=float, copy=True)
        if state.ndim != 1 or not np.all(np.isfinite(state)):
            raise ValueError("state must be a finite vector.")
        if effectiveness.ndim != 2 or not np.all(np.isfinite(effectiveness)):
            raise ValueError("effectiveness must be a finite matrix.")
        state.setflags(write=False)
        effectiveness.setflags(write=False)
        object.__setattr__(self, "state", state)
        object.__setattr__(self, "effectiveness", effectiveness)


def estimate_control_effectiveness(
    residual_function: Any,
    reference_commands: Any,
    *,
    step: float = 1.0e-3,
) -> np.ndarray:
    """Estimate a residual/control Jacobian with central finite differences."""
    if not callable(residual_function):
        raise TypeError("residual_function must be callable.")
    commands = np.asarray(reference_commands, dtype=float)
    if commands.ndim != 1 or commands.size < 1 or not np.all(np.isfinite(commands)):
        raise ValueError("reference_commands must be a finite non-empty vector.")
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("step must be finite and positive.")
    baseline = np.asarray(residual_function(commands.copy()), dtype=float)
    if baseline.ndim != 1 or baseline.size < 1 or not np.all(np.isfinite(baseline)):
        raise ValueError("residual_function must return a finite non-empty vector.")
    matrix = np.empty((baseline.size, commands.size), dtype=float)
    for index, command in enumerate(commands):
        delta = float(step * max(abs(float(command)), 1.0))
        plus = commands.copy()
        minus = commands.copy()
        plus[index] += delta
        minus[index] -= delta
        high = np.asarray(residual_function(plus), dtype=float)
        low = np.asarray(residual_function(minus), dtype=float)
        if high.shape != baseline.shape or low.shape != baseline.shape:
            raise ValueError("Residual shape changed during control-effectiveness perturbation.")
        if not np.all(np.isfinite(high)) or not np.all(np.isfinite(low)):
            raise ValueError("Residual callback returned non-finite perturbation values.")
        matrix[:, index] = (high - low) / (2.0 * delta)
    return matrix


def allocate_control_commands(
    control_effectiveness: Any,
    target_residual: Any,
    *,
    control_names: tuple[str, ...] | None = None,
    lower_bounds: Any = None,
    upper_bounds: Any = None,
    residual_weights: Any = None,
    command_weights: Any = None,
    previous_commands: Any = None,
    regularization: float = 1.0e-8,
) -> ControlCommandAllocation:
    """Solve bounded, regularized least-squares control allocation.

    Minimizes weighted residual error plus a regularization penalty around
    previous_commands. Bounds are in physical actuator units (normally radians).
    Infeasible targets are reported through the achieved residual and saturation.
    """
    matrix = np.asarray(control_effectiveness, dtype=float)
    target = np.asarray(target_residual, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise ValueError("control_effectiveness must have shape (n_residuals, n_controls).")
    if target.shape != (matrix.shape[0],):
        raise ValueError("target_residual must match the effectiveness row count.")
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(target)):
        raise ValueError("Effectiveness and target residual must be finite.")
    n_residuals, n_controls = matrix.shape
    names = tuple(control_names or tuple(f"control_{i}" for i in range(n_controls)))
    if len(names) != n_controls or len(set(names)) != n_controls or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("control_names must contain one unique non-empty name per actuator.")

    def finite_vector(value: Any, default: np.ndarray, name: str) -> np.ndarray:
        result = default if value is None else np.asarray(value, dtype=float)
        if result.shape != default.shape or not np.all(np.isfinite(result)):
            raise ValueError(f"{name} must be a finite vector with shape {default.shape}.")
        return np.asarray(result, dtype=float)

    def bound_vector(value: Any, default: np.ndarray, name: str) -> np.ndarray:
        result = default if value is None else np.asarray(value, dtype=float)
        if result.shape != default.shape or np.any(np.isnan(result)):
            raise ValueError(f"{name} must be a non-NaN vector with shape {default.shape}.")
        return np.asarray(result, dtype=float)

    lower = bound_vector(lower_bounds, np.full(n_controls, -np.inf), "lower_bounds")
    upper = bound_vector(upper_bounds, np.full(n_controls, np.inf), "upper_bounds")
    if np.any(lower >= upper):
        raise ValueError("Actuator bounds must satisfy lower < upper and may not contain NaN.")
    residual_scale = finite_vector(residual_weights, np.ones(n_residuals), "residual_weights")
    actuator_scale = finite_vector(command_weights, np.ones(n_controls), "command_weights")
    previous = finite_vector(previous_commands, np.zeros(n_controls), "previous_commands")
    if np.any(residual_scale <= 0.0) or np.any(actuator_scale <= 0.0):
        raise ValueError("Residual and command weights must be positive.")
    penalty = float(regularization)
    if not np.isfinite(penalty) or penalty < 0.0:
        raise ValueError("regularization must be finite and non-negative.")

    root_penalty = np.sqrt(penalty)
    augmented_matrix = np.vstack((
        residual_scale[:, None] * matrix,
        root_penalty * np.diag(actuator_scale),
    ))
    augmented_target = np.concatenate((
        residual_scale * target,
        root_penalty * actuator_scale * previous,
    ))
    try:
        from scipy.optimize import lsq_linear
    except ImportError as error:
        raise ImportError("allocate_control_commands requires scipy.") from error
    solution = lsq_linear(
        augmented_matrix,
        augmented_target,
        bounds=(lower, upper),
        method="trf",
        tol=1.0e-12,
        max_iter=500,
        lsmr_tol="auto",
    )
    commands = np.asarray(solution.x, dtype=float)
    achieved = matrix @ commands
    residual = achieved - target
    saturated = tuple(
        names[index]
        for index, active in enumerate(solution.active_mask)
        if active != 0
    )
    return ControlCommandAllocation(
        commands=commands,
        achieved_residual=achieved,
        residual=residual,
        weighted_residual_norm=float(np.linalg.norm(residual_scale * residual)),
        saturated_controls=saturated,
        success=bool(solution.success),
        optimality=float(max(0.0, solution.optimality)),
    )



def _native_derivative_value(conditions: Any, name: str, point_index: int | None) -> float:
    derivatives = getattr(getattr(conditions, "static_stability", None), "derivatives", None)
    if derivatives is None:
        raise ValueError("Native RCAIDE conditions are missing static-stability derivatives.")
    value = getattr(derivatives, name, None)
    if value is None:
        raise ValueError(f"Native RCAIDE derivatives are missing {name!r}.")
    values = np.asarray(value, dtype=float).reshape(-1)
    if values.size < 1 or not np.all(np.isfinite(values)):
        raise ValueError(f"Native RCAIDE derivative {name!r} must be finite and non-empty.")
    if point_index is None:
        return float(np.mean(values))
    if isinstance(point_index, bool) or int(point_index) != point_index:
        raise ValueError("point_index must be an integer or None.")
    index = int(point_index)
    if index < 0:
        index += values.size
    if index < 0 or index >= values.size:
        raise IndexError(f"point_index {point_index} is outside derivative history {name!r}.")
    return float(values[index])


def extract_native_vlm_trim_effectiveness(
    conditions: Any,
    control_channels: Mapping[str, str],
    *,
    point_index: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract native RCAIDE VLM [CLift, CM] derivatives for trim allocation.

    control_channels maps physical actuator names to the VLM registry suffix:
    e.g. elevator -> 'e', flap -> 'f', and an Elevon's symmetric pitch channel
    -> 'pe'. The returned flight vector is d[CLift, CM]/d(alpha); the matrix
    columns are d[CLift, CM]/d(delta_control). Derivatives may be selected at
    one control point or averaged across a single segment's history.
    """
    if not isinstance(control_channels, Mapping) or not control_channels:
        raise ValueError("control_channels must map physical control names to VLM suffixes.")
    names = tuple(control_channels)
    suffixes = tuple(control_channels.values())
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Physical control names must be non-empty strings.")
    if any(not isinstance(suffix, str) or not suffix.strip() for suffix in suffixes):
        raise ValueError("VLM control-channel suffixes must be non-empty strings.")
    if len(set(names)) != len(names):
        raise ValueError("Physical control names must be unique.")
    flight = np.asarray([
        _native_derivative_value(conditions, "Clift_alpha", point_index),
        _native_derivative_value(conditions, "CM_alpha", point_index),
    ], dtype=float)
    controls = np.column_stack([
        [
            _native_derivative_value(conditions, f"Clift_delta_{suffix}", point_index),
            _native_derivative_value(conditions, f"CM_delta_{suffix}", point_index),
        ]
        for suffix in suffixes
    ])
    return flight, controls


def build_native_vlm_control_effectiveness_schedule(
    state_names: tuple[str, ...],
    control_channels: Mapping[str, str],
    sample_states: Any,
    native_conditions: Any,
    *,
    state_scales: Any = None,
    neighbors: int = 8,
    power: float = 2.0,
    max_normalized_distance: float | None = None,
    point_index: int | None = None,
) -> ControlEffectivenessSchedule:
    """Build a state-indexed schedule directly from native RCAIDE VLM outputs."""
    states = np.asarray(sample_states, dtype=float)
    conditions_list = tuple(native_conditions)
    if states.ndim != 2 or len(conditions_list) != states.shape[0]:
        raise ValueError("native_conditions must provide one condition object per sample state.")
    matrices = [
        extract_native_vlm_trim_effectiveness(
            conditions, control_channels, point_index=point_index
        )[1]
        for conditions in conditions_list
    ]
    return ControlEffectivenessSchedule(
        state_names=state_names,
        control_names=tuple(control_channels),
        sample_states=states,
        effectiveness=np.stack(matrices, axis=0),
        state_scales=state_scales,
        neighbors=neighbors,
        power=power,
        max_normalized_distance=max_normalized_distance,
    )



def build_native_vlm_schedule_from_mission(
    mission_result: Any,
    control_channels: Mapping[str, str],
    *,
    layout_fraction: float,
    segment_tags: tuple[str, ...] = ("climb", "cruise", "descent"),
    state_names: tuple[str, ...] = ("layout_fraction", "mach", "alpha_rad", "cg_x_m"),
    state_scales: Any = None,
    neighbors: int = 8,
    power: float = 2.0,
    max_normalized_distance: float | None = None,
) -> ControlEffectivenessSchedule:
    """Build an E(layout, Mach, alpha, CG) schedule from native Mission histories.

    Each control point in the selected mission segments becomes one schedule
    sample. The control Jacobian is read from the native RCAIDE static-stability
    derivative fields at that exact point; no generic or hand-tuned derivative
    values are introduced.
    """
    fraction = float(layout_fraction)
    if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("layout_fraction must lie in [0, 1].")
    allowed = {
        "layout_fraction", "mach", "alpha_rad", "cg_x_m",
    }
    names = tuple(state_names)
    if not names or any(name not in allowed for name in names) or len(set(names)) != len(names):
        raise ValueError(f"state_names must be unique members of {sorted(allowed)}.")
    if not segment_tags:
        raise ValueError("segment_tags must select at least one mission segment.")
    state_rows = []
    conditions_list = []
    for segment_tag in segment_tags:
        try:
            conditions = mission_result.segments[segment_tag].conditions
            mach = np.asarray(conditions.freestream.mach_number, dtype=float).reshape(-1)
            alpha = np.asarray(conditions.aerodynamics.angles.alpha, dtype=float).reshape(-1)
            cg = np.asarray(
                conditions.weights.vehicle.global_center_of_gravity, dtype=float
            ).reshape((-1, 3))
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Mission segment {segment_tag!r} is missing Mach, alpha or CG histories."
            ) from error
        if mach.size < 1 or alpha.size != mach.size or cg.shape[0] != mach.size:
            raise ValueError(f"Mission segment {segment_tag!r} has inconsistent state histories.")
        for index in range(mach.size):
            values = {
                "layout_fraction": fraction,
                "mach": float(mach[index]),
                "alpha_rad": float(alpha[index]),
                "cg_x_m": float(cg[index, 0]),
            }
            state_rows.append([values[name] for name in names])
            conditions_list.append((conditions, index))
    matrices = [
        extract_native_vlm_trim_effectiveness(
            conditions, control_channels, point_index=index
        )[1]
        for conditions, index in conditions_list
    ]
    return ControlEffectivenessSchedule(
        state_names=names,
        control_names=tuple(control_channels),
        sample_states=np.asarray(state_rows, dtype=float),
        effectiveness=np.stack(matrices, axis=0),
        state_scales=state_scales,
        neighbors=neighbors,
        power=power,
        max_normalized_distance=max_normalized_distance,
    )



def build_native_vlm_schedule_from_missions(
    mission_cases: Mapping[float, Any],
    control_channels: Mapping[str, str],
    *,
    segment_tags: tuple[str, ...] = ("climb", "cruise", "descent"),
    state_names: tuple[str, ...] = ("layout_fraction", "mach", "alpha_rad", "cg_x_m"),
    state_scales: Any = None,
    neighbors: int = 8,
    power: float = 2.0,
    max_normalized_distance: float | None = None,
) -> ControlEffectivenessSchedule:
    """Combine native mission histories from multiple layout fractions.

    mission_cases maps each validated layout fraction (0=737 reference,
    1=BWB reference, intermediate values=transition candidates) to its native
    RCAIDE mission result. The resulting schedule interpolates across layout
    and operating state without extrapolating beyond the combined sample box.
    """
    if not isinstance(mission_cases, Mapping) or not mission_cases:
        raise ValueError("mission_cases must map at least one layout fraction to a mission result.")
    state_blocks = []
    effectiveness_blocks = []
    for fraction, mission_result in sorted(mission_cases.items(), key=lambda item: float(item[0])):
        schedule = build_native_vlm_schedule_from_mission(
            mission_result,
            control_channels,
            layout_fraction=float(fraction),
            segment_tags=segment_tags,
            state_names=state_names,
            state_scales=state_scales,
            neighbors=neighbors,
            power=power,
            max_normalized_distance=max_normalized_distance,
        )
        state_blocks.append(schedule.sample_states)
        effectiveness_blocks.append(schedule.effectiveness)
    return ControlEffectivenessSchedule(
        state_names=state_names,
        control_names=tuple(control_channels),
        sample_states=np.concatenate(state_blocks, axis=0),
        effectiveness=np.concatenate(effectiveness_blocks, axis=0),
        state_scales=state_scales,
        neighbors=neighbors,
        power=power,
        max_normalized_distance=max_normalized_distance,
    )



def allocate_mission_segment_commands(
    schedule: ControlEffectivenessSchedule,
    segment_states: Mapping[str, Any],
    target_residuals: Mapping[str, Any],
    **allocation_options: Any,
) -> dict[str, dict[str, float]]:
    """Allocate one scheduled command vector for each named Mission segment."""
    if not isinstance(segment_states, Mapping) or not segment_states:
        raise ValueError("segment_states must map mission segment tags to flight states.")
    if not isinstance(target_residuals, Mapping) or set(target_residuals) != set(segment_states):
        raise ValueError("target_residuals must have exactly the same segment tags as segment_states.")
    commands_by_segment = {}
    for segment_tag, state in segment_states.items():
        if not isinstance(segment_tag, str) or not segment_tag.strip():
            raise ValueError("Mission segment tags must be non-empty strings.")
        allocation = allocate_scheduled_controls(
            schedule,
            state,
            target_residuals[segment_tag],
            **allocation_options,
        )
        if not allocation.allocation.success:
            raise RuntimeError(f"Control allocation failed for mission segment {segment_tag!r}.")
        commands_by_segment[segment_tag] = {
            name: float(value)
            for name, value in zip(schedule.control_names, allocation.allocation.commands)
        }
    return commands_by_segment


def allocate_scheduled_controls(
    schedule: ControlEffectivenessSchedule,
    state: Any,
    target_residual: Any,
    **allocation_options: Any,
) -> ScheduledControlAllocation:
    """Interpolate a state-dependent Jacobian and allocate bounded commands."""
    if not isinstance(schedule, ControlEffectivenessSchedule):
        raise TypeError("schedule must be a ControlEffectivenessSchedule.")
    state_vector = schedule._state_vector(state)
    matrix = schedule.evaluate(state_vector)
    allocation = allocate_control_commands(
        matrix,
        target_residual,
        control_names=schedule.control_names,
        **allocation_options,
    )
    return ScheduledControlAllocation(
        state=state_vector,
        effectiveness=matrix,
        allocation=allocation,
    )


__all__ = [
    "ControlAllocation",
    "ControlCommandAllocation",
    "ControlEffectivenessSchedule",
    "ScheduledControlAllocation",
    "allocate_control_authority",
    "allocate_control_commands",
    "allocate_mission_segment_commands",
    "allocate_scheduled_controls",
    "build_native_vlm_control_effectiveness_schedule",
    "build_native_vlm_schedule_from_mission",
    "build_native_vlm_schedule_from_missions",
    "estimate_control_effectiveness",
    "extract_native_vlm_trim_effectiveness",
]

