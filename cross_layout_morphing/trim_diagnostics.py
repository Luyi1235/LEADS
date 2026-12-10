"""Per-control-point diagnostics for native RCAIDE Mission trim results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np


_MISSING = object()
_RESIDUAL_NAMES = (
    "force_x",
    "force_y",
    "force_z",
    "moment_x",
    "moment_y",
    "moment_z",
)


def _member(container: Any, name: str, default: Any = _MISSING) -> Any:
    if isinstance(container, Mapping):
        return container.get(name, default)
    return getattr(container, name, default)


def _readonly_float_mapping(values: Mapping[str, float]) -> Mapping[str, float]:
    return MappingProxyType({str(key): float(value) for key, value in values.items()})


@dataclass(frozen=True)
class SegmentTrimDiagnostics:
    """Solver, residual and control-bound diagnostics for one Mission segment."""

    segment_tag: str
    control_point_count: int
    solver_converged: bool | None
    network_converged: bool | None
    residual_max_abs: Mapping[str, float]
    residual_rms: Mapping[str, float]
    control_min: Mapping[str, float]
    control_max: Mapping[str, float]
    control_bound_hits: Mapping[str, int]
    control_bound_violations: Mapping[str, int]
    passed: bool
    issues: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.segment_tag, str) or not self.segment_tag.strip():
            raise ValueError("segment_tag must be a non-empty string.")
        if isinstance(self.control_point_count, bool) or self.control_point_count < 0:
            raise ValueError("control_point_count must be a non-negative integer.")
        for name in (
            "residual_max_abs",
            "residual_rms",
            "control_min",
            "control_max",
        ):
            object.__setattr__(self, name, _readonly_float_mapping(getattr(self, name)))
        for name in ("control_bound_hits", "control_bound_violations"):
            object.__setattr__(
                self,
                name,
                MappingProxyType(
                    {str(key): int(value) for key, value in getattr(self, name).items()}
                ),
            )
        object.__setattr__(self, "issues", tuple(self.issues))


@dataclass(frozen=True)
class MissionTrimDiagnostics:
    """Immutable summary of trim validity across selected Mission segments."""

    segments: tuple[SegmentTrimDiagnostics, ...]
    passed: bool
    issues: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "segments", tuple(self.segments))
        object.__setattr__(self, "issues", tuple(self.issues))
        expected = not self.issues and all(segment.passed for segment in self.segments)
        if bool(self.passed) != expected:
            raise ValueError("MissionTrimDiagnostics.passed must match its segment reports.")


def _active_residual_tolerances(segment: Any) -> dict[str, float]:
    flags = _member(segment, "flight_dynamics", None)
    active = []
    for name in _RESIDUAL_NAMES:
        flag = _member(flags, name, False)
        if isinstance(flag, (bool, np.bool_)) and bool(flag):
            active.append(name)
    if not active:
        # A useful default for light-weight adapters and older Mission objects.
        active = ["force_x", "force_z"]
    return {name: 1.0e-5 for name in active}


def _validated_residual_tolerances(
    residual_tolerances: Mapping[str, float] | None,
) -> dict[str, float] | None:
    if residual_tolerances is None:
        return None
    if not isinstance(residual_tolerances, Mapping) or not residual_tolerances:
        raise ValueError("residual_tolerances must be a non-empty mapping or None.")
    result: dict[str, float] = {}
    for name, tolerance in residual_tolerances.items():
        if name not in _RESIDUAL_NAMES:
            raise ValueError(f"Unsupported flight-dynamics residual {name!r}.")
        value = float(tolerance)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"Tolerance for {name!r} must be finite and positive.")
        result[name] = value
    return result


def diagnose_mission_trim(
    mission_result: Any,
    *,
    segment_tags: Sequence[str] | None = None,
    residual_tolerances: Mapping[str, float] | None = None,
    control_names: Sequence[str] = (),
    require_solver_converged: bool = True,
    bound_tolerance: float = 1.0e-8,
) -> MissionTrimDiagnostics:
    """Inspect native RCAIDE solver flags, every residual node and selected controls.

    RCAIDE's flight-dynamics residuals are normalized as force/mass minus
    acceleration and moment/Iyy minus angular acceleration. Tolerances therefore
    apply to those residual arrays, not directly to newtons or newton-metres.

    When residual_tolerances is omitted, the function checks the equations
    enabled by segment.flight_dynamics, defaulting to force_x and force_z when
    that metadata is unavailable. Set, for example,
    {"force_x": 1e-5, "force_z": 1e-5, "moment_y": 1e-5} to require full
    longitudinal force and pitch-moment closure.

    Controls are read from state.unknowns.mission and checked against the
    corresponding unknowns_lower_bounds/unknowns_upper_bounds arrays. A
    command exactly at a bound is reported as saturation, not as a violation.
    """
    if not isinstance(require_solver_converged, bool):
        raise TypeError("require_solver_converged must be boolean.")
    bound_tol = float(bound_tolerance)
    if not np.isfinite(bound_tol) or bound_tol < 0.0:
        raise ValueError("bound_tolerance must be finite and non-negative.")

    explicit_tolerances = _validated_residual_tolerances(residual_tolerances)
    if isinstance(control_names, (str, bytes)) or not isinstance(control_names, Sequence):
        raise TypeError("control_names must be a sequence of control-variable names.")
    controls = tuple(control_names)
    if any(not isinstance(name, str) or not name.strip() for name in controls):
        raise ValueError("control_names must contain non-empty strings.")
    if len(set(controls)) != len(controls):
        raise ValueError("control_names must not contain duplicates.")

    segments_container = _member(mission_result, "segments", _MISSING)
    if segments_container is _MISSING or not callable(getattr(segments_container, "items", None)):
        raise TypeError("mission_result must expose an ordered segments mapping.")
    available = dict(segments_container.items())
    if segment_tags is None:
        selected_tags = tuple(available)
    else:
        if isinstance(segment_tags, (str, bytes)) or not isinstance(segment_tags, Sequence):
            raise TypeError("segment_tags must be a sequence of segment tags.")
        selected_tags = tuple(segment_tags)
        if not selected_tags or any(not isinstance(tag, str) or not tag.strip() for tag in selected_tags):
            raise ValueError("segment_tags must contain non-empty strings.")
        if len(set(selected_tags)) != len(selected_tags):
            raise ValueError("segment_tags must not contain duplicates.")
        missing = [tag for tag in selected_tags if tag not in available]
        if missing:
            raise KeyError(f"Mission is missing requested segments: {missing}.")

    if not selected_tags:
        raise ValueError("Mission contains no segments to diagnose.")

    reports: list[SegmentTrimDiagnostics] = []
    for tag in selected_tags:
        segment = available[tag]
        state = _member(segment, "state", None)
        numerics = _member(state, "numerics", None)
        mission_solver = _member(numerics, "mission_solver", None)
        network_solver = _member(numerics, "network_solver", None)
        solver_value = _member(mission_solver, "converged", None)
        network_value = _member(network_solver, "converged", None)
        solver_converged = (
            bool(solver_value)
            if isinstance(solver_value, (bool, np.bool_))
            else None
        )
        network_converged = (
            bool(network_value)
            if isinstance(network_value, (bool, np.bool_))
            else None
        )

        issues: list[str] = []
        if require_solver_converged and solver_converged is not True:
            issues.append(
                "mission solver did not report convergence"
                if solver_converged is False
                else "mission solver convergence flag is missing"
            )
        if network_converged is False:
            issues.append("network solver did not converge")

        tolerances = (
            explicit_tolerances
            if explicit_tolerances is not None
            else _active_residual_tolerances(segment)
        )
        residuals = _member(_member(state, "residuals", None), "mission", None)
        residual_max: dict[str, float] = {}
        residual_rms: dict[str, float] = {}
        control_point_count = 0

        for name, tolerance in tolerances.items():
            raw = _member(residuals, name, _MISSING)
            if raw is _MISSING or raw is None:
                issues.append(f"missing required {name} residual")
                continue
            try:
                values = np.asarray(raw, dtype=float)
            except (TypeError, ValueError):
                issues.append(f"{name} residual is not a numeric array")
                continue
            if values.ndim < 1 or values.size == 0:
                issues.append(f"{name} residual must have a non-empty control-point axis")
                continue
            if not np.all(np.isfinite(values)):
                issues.append(f"{name} residual contains NaN or infinity")
                continue
            count = int(values.shape[0])
            if control_point_count == 0:
                control_point_count = count
            elif count != control_point_count:
                issues.append(
                    f"{name} residual has {count} control points; expected {control_point_count}"
                )
            absolute = np.abs(values)
            maximum = float(np.max(absolute))
            residual_max[name] = maximum
            residual_rms[name] = float(np.sqrt(np.mean(np.square(values))))
            if maximum > tolerance:
                issues.append(
                    f"{name} residual max {maximum:.6g} exceeds tolerance {tolerance:.6g}"
                )

        unknowns = _member(_member(state, "unknowns", None), "mission", None)
        lower_group = _member(
            _member(state, "unknowns_lower_bounds", None), "mission", None
        )
        upper_group = _member(
            _member(state, "unknowns_upper_bounds", None), "mission", None
        )
        control_min: dict[str, float] = {}
        control_max: dict[str, float] = {}
        bound_hits: dict[str, int] = {}
        bound_violations: dict[str, int] = {}

        for name in controls:
            raw = _member(unknowns, name, _MISSING)
            if raw is _MISSING or raw is None:
                issues.append(f"missing requested control unknown {name}")
                continue
            try:
                values = np.asarray(raw, dtype=float)
            except (TypeError, ValueError):
                issues.append(f"control unknown {name} is not a numeric array")
                continue
            if values.ndim < 1 or values.size == 0 or not np.all(np.isfinite(values)):
                issues.append(f"control unknown {name} must be a finite array with a control-point axis")
                continue
            if control_point_count and values.shape[0] != control_point_count:
                issues.append(
                    f"control {name} has {values.shape[0]} control points; expected {control_point_count}"
                )
            control_min[name] = float(np.min(values))
            control_max[name] = float(np.max(values))

            lower_raw = _member(lower_group, name, _MISSING)
            upper_raw = _member(upper_group, name, _MISSING)
            lower = upper = None
            try:
                if lower_raw is not _MISSING and lower_raw is not None:
                    lower = np.broadcast_to(np.asarray(lower_raw, dtype=float), values.shape)
                if upper_raw is not _MISSING and upper_raw is not None:
                    upper = np.broadcast_to(np.asarray(upper_raw, dtype=float), values.shape)
            except (TypeError, ValueError):
                issues.append(f"control {name} bounds cannot be broadcast to its control history")
                continue
            if (lower is not None and np.any(np.isnan(lower))) or (
                upper is not None and np.any(np.isnan(upper))
            ):
                issues.append(f"control {name} bounds contain NaN")
                continue
            if lower is not None and upper is not None and np.any(lower > upper):
                issues.append(f"control {name} lower bounds exceed upper bounds")
                continue

            hit_mask = np.zeros(values.shape, dtype=bool)
            violation_mask = np.zeros(values.shape, dtype=bool)
            if lower is not None:
                finite_lower = np.isfinite(lower)
                lower_scale = np.maximum(1.0, np.abs(np.where(finite_lower, lower, 0.0)))
                hit_mask |= finite_lower & (np.abs(values - lower) <= bound_tol * lower_scale)
                violation_mask |= finite_lower & (values < lower - bound_tol * lower_scale)
            if upper is not None:
                finite_upper = np.isfinite(upper)
                upper_scale = np.maximum(1.0, np.abs(np.where(finite_upper, upper, 0.0)))
                hit_mask |= finite_upper & (np.abs(values - upper) <= bound_tol * upper_scale)
                violation_mask |= finite_upper & (values > upper + bound_tol * upper_scale)

            bound_hits[name] = int(np.count_nonzero(hit_mask))
            bound_violations[name] = int(np.count_nonzero(violation_mask))
            if bound_violations[name]:
                issues.append(
                    f"control {name} violates its declared bounds at "
                    f"{bound_violations[name]} entries"
                )

        if control_point_count == 0:
            count_value = _member(numerics, "number_of_control_points", 0)
            try:
                control_point_count = max(0, int(count_value))
            except (TypeError, ValueError):
                control_point_count = 0

        reports.append(
            SegmentTrimDiagnostics(
                segment_tag=str(tag),
                control_point_count=control_point_count,
                solver_converged=solver_converged,
                network_converged=network_converged,
                residual_max_abs=residual_max,
                residual_rms=residual_rms,
                control_min=control_min,
                control_max=control_max,
                control_bound_hits=bound_hits,
                control_bound_violations=bound_violations,
                passed=not issues,
                issues=tuple(issues),
            )
        )

    return MissionTrimDiagnostics(
        segments=tuple(reports),
        passed=all(report.passed for report in reports),
    )


__all__ = [
    "MissionTrimDiagnostics",
    "SegmentTrimDiagnostics",
    "diagnose_mission_trim",
]
