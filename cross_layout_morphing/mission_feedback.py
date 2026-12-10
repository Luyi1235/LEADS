"""Sequential Mission warm-start from converged prior-segment solver unknowns."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MissionFeedbackRecord:
    """Diagnostics for one previous-to-next segment unknown hand-off."""

    source_segment: str
    target_segment: str
    status: str
    source_converged: bool | None
    seeded_unknowns: tuple[str, ...] = ()
    clipped_unknowns: tuple[str, ...] = ()
    skipped_unknowns: Mapping[str, str] | None = None
    seeded_values: Mapping[str, tuple[float, ...]] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "seeded_unknowns", tuple(self.seeded_unknowns))
        object.__setattr__(self, "clipped_unknowns", tuple(self.clipped_unknowns))
        object.__setattr__(self, "skipped_unknowns", MappingProxyType(dict(self.skipped_unknowns or {})))
        values = {str(k): tuple(float(v) for v in vals) for k, vals in (self.seeded_values or {}).items()}
        object.__setattr__(self, "seeded_values", MappingProxyType(values))


def _get(container: Any, key: str, default: Any = None) -> Any:
    if isinstance(container, Mapping):
        return container.get(key, default)
    return getattr(container, key, default)


def _solver_converged(segment: Any) -> bool | None:
    solver = getattr(getattr(getattr(segment, "state", None), "numerics", None), "mission_solver", None)
    value = getattr(solver, "converged", None)
    return None if value is None else bool(value)


def _seed_one_segment(
    source_tag: str, source_segment: Any, target_tag: str, target_segment: Any, *,
    groups: tuple[str, ...], selected_keys: Mapping[str, tuple[str, ...]] | None,
    require_converged: bool, clip_to_bounds: bool, relaxation: float,
) -> MissionFeedbackRecord:
    converged = _solver_converged(source_segment)
    if require_converged and converged is not True:
        return MissionFeedbackRecord(source_tag, target_tag, "previous_not_converged", converged)

    source_state, target_state = source_segment.state, target_segment.state
    source_unknowns, target_unknowns = source_state.unknowns, target_state.unknowns
    lower_root = getattr(target_state, "unknowns_lower_bounds", None)
    upper_root = getattr(target_state, "unknowns_upper_bounds", None)
    seeded, clipped, skipped, values = [], [], {}, {}

    for group in groups:
        src_group, dst_group = _get(source_unknowns, group), _get(target_unknowns, group)
        if src_group is None or dst_group is None:
            skipped[group] = "unknown_group_missing"
            continue
        if selected_keys is None or group not in selected_keys:
            keys = tuple(k for k in (dst_group.keys() if isinstance(dst_group, Mapping) else vars(dst_group)) if k != "tag")
        else:
            keys = selected_keys[group]
        lower_group, upper_group = _get(lower_root, group), _get(upper_root, group)

        for key in keys:
            path = f"{group}.{key}"
            src, dst = _get(src_group, key), _get(dst_group, key)
            if src is None or dst is None:
                skipped[path] = "unknown_missing_on_one_segment"
                continue
            if not isinstance(src, np.ndarray) or not isinstance(dst, np.ndarray):
                skipped[path] = "unknown_is_not_mutable_array"
                continue
            if src.ndim < 1 or dst.ndim < 1:
                skipped[path] = "unknown_has_no_control_point_axis"
                continue
            if src.dtype.kind != "f" or dst.dtype.kind != "f":
                skipped[path] = "unknown_is_not_float_array"
                continue
            if not dst.flags.writeable:
                skipped[path] = "target_unknown_is_read_only"
                continue
            final = np.asarray(src[-1], dtype=float)
            if dst.shape[1:] != final.shape:
                skipped[path] = "unknown_trailing_shape_mismatch"
                continue
            if not np.all(np.isfinite(final)):
                skipped[path] = "previous_final_unknown_is_non_finite"
                continue

            lower = upper = None
            if clip_to_bounds:
                try:
                    lv, uv = _get(lower_group, key), _get(upper_group, key)
                    lower = None if lv is None else np.broadcast_to(np.asarray(lv, dtype=float), dst.shape)
                    upper = None if uv is None else np.broadcast_to(np.asarray(uv, dtype=float), dst.shape)
                except (TypeError, ValueError):
                    skipped[path] = "unknown_bounds_or_shape_not_broadcastable"
                    continue
                if (lower is not None and np.any(np.isnan(lower))) or (upper is not None and np.any(np.isnan(upper))):
                    skipped[path] = "unknown_bounds_are_invalid"
                    continue
                if lower is not None and upper is not None and np.any(lower > upper):
                    skipped[path] = "unknown_bounds_are_inconsistent"
                    continue

            candidate = np.broadcast_to(final, dst.shape).astype(float, copy=True)
            original = candidate.copy()
            if lower is not None:
                candidate = np.maximum(candidate, lower)
            if upper is not None:
                candidate = np.minimum(candidate, upper)
            if not np.array_equal(candidate, original):
                clipped.append(path)

            current = dst.astype(float, copy=False)
            updated = current + relaxation * (candidate - current)
            if lower is not None:
                updated = np.maximum(updated, lower)
            if upper is not None:
                updated = np.minimum(updated, upper)
            if not np.all(np.isfinite(updated)):
                skipped[path] = "seeded_unknown_would_be_non_finite"
                continue
            dst[...] = updated.astype(dst.dtype, copy=False)
            seeded.append(path)
            values[path] = tuple(float(v) for v in np.asarray(dst[0], dtype=float).reshape(-1))

    return MissionFeedbackRecord(
        source_tag, target_tag, "seeded" if seeded else "no_seedable_unknowns",
        converged, tuple(seeded), tuple(clipped), skipped, values,
    )


def install_sequential_mission_feedback(
    mission: Any, *, unknown_groups: Sequence[str] = ("mission", "network"),
    unknown_keys: Mapping[str, Sequence[str]] | None = None,
    require_converged: bool = True, clip_to_bounds: bool = True,
    relaxation: float = 1.0,
) -> list[MissionFeedbackRecord]:
    """Seed each segment's solver unknowns from the prior converged segment.

    RCAIDE remains responsible for sequential solving and physical state.initials
    transfer. This adapter only improves downstream solver initial guesses; it
    does not enforce control continuity or actuator slew-rate limits.
    """
    segments = getattr(mission, "segments", None)
    if segments is None or not callable(getattr(segments, "items", None)):
        raise TypeError("mission must expose an ordered segments mapping.")
    items = list(segments.items())
    if len(items) < 2:
        raise ValueError("sequential mission feedback requires at least two segments.")
    tags = tuple(tag for tag, _ in items)
    if any(not isinstance(tag, str) or not tag.strip() for tag in tags):
        raise ValueError("mission segment tags must be non-empty strings.")
    if isinstance(unknown_groups, (str, bytes)):
        raise TypeError("unknown_groups must be a sequence, not a string.")
    groups = tuple(unknown_groups)
    if not groups or len(set(groups)) != len(groups) or any(g not in ("mission", "network") for g in groups):
        raise ValueError("unknown_groups must contain unique values from ('mission', 'network').")
    if not isinstance(require_converged, bool) or not isinstance(clip_to_bounds, bool):
        raise TypeError("require_converged and clip_to_bounds must be boolean.")
    fraction = float(relaxation)
    if not np.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError("relaxation must lie in (0, 1].")

    selected: dict[str, tuple[str, ...]] | None = None
    if unknown_keys is not None:
        if not isinstance(unknown_keys, Mapping) or set(unknown_keys) - set(groups):
            raise ValueError("unknown_keys must map selected groups to key sequences.")
        selected = {}
        for group, keys in unknown_keys.items():
            if isinstance(keys, (str, bytes)):
                raise TypeError(f"unknown_keys[{group!r}] must be a sequence, not a string.")
            key_tuple = tuple(keys)
            if len(set(key_tuple)) != len(key_tuple) or any(not isinstance(k, str) or not k.strip() for k in key_tuple):
                raise ValueError(f"unknown_keys[{group!r}] must contain unique non-empty strings.")
            selected[group] = key_tuple

    process = getattr(mission, "process", None)
    native_converge = getattr(process, "converge", None)
    if not callable(native_converge):
        raise TypeError("mission.process.converge must be callable.")
    if getattr(mission, "_cross_layout_feedback_installed", False):
        raise ValueError("sequential mission feedback is already installed on this mission.")

    history: list[MissionFeedbackRecord] = []

    def converge_with_feedback(mission_object: Any) -> Any:
        current_items = list(mission_object.segments.items())
        if tuple(tag for tag, _ in current_items) != tags:
            raise RuntimeError("mission segment order changed after feedback installation.")
        originals = []
        try:
            for index, (target_tag, target_segment) in enumerate(current_items):
                original_evaluate = target_segment.evaluate
                originals.append((target_segment, original_evaluate))
                if index == 0:
                    continue
                source_tag, source_segment = current_items[index - 1]

                def evaluate_with_feedback(
                    *args: Any, _original: Any = original_evaluate,
                    _source_tag: str = source_tag, _source: Any = source_segment,
                    _target_tag: str = target_tag, _target: Any = target_segment,
                    **kwargs: Any,
                ) -> Any:
                    history.append(_seed_one_segment(
                        _source_tag, _source, _target_tag, _target,
                        groups=groups, selected_keys=selected,
                        require_converged=require_converged,
                        clip_to_bounds=clip_to_bounds, relaxation=fraction,
                    ))
                    return _original(*args, **kwargs)

                target_segment.evaluate = evaluate_with_feedback
            return native_converge(mission_object)
        finally:
            for segment, original_evaluate in originals:
                segment.evaluate = original_evaluate

    converge_with_feedback.__name__ = getattr(native_converge, "__name__", "converge_with_feedback")
    mission.process.converge = converge_with_feedback
    mission.cross_layout_feedback_records = history
    mission._cross_layout_feedback_installed = True
    return history


def mission_feedback_records(mission: Any) -> tuple[MissionFeedbackRecord, ...]:
    """Return diagnostics recorded by the installed sequential feedback wrapper."""
    return tuple(getattr(mission, "cross_layout_feedback_records", ()))


__all__ = [
    "MissionFeedbackRecord",
    "install_sequential_mission_feedback",
    "mission_feedback_records",
]
