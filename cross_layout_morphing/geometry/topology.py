"""Topology-aware activation for fixed-grid cross-layout aircraft morphing.

The geometry arrays remain fixed-size and differentiable. Patch activation
weights describe whether a mapped patch participates in a layout at a given
morph fraction; they do not scale or collapse the patch coordinates.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from types import MappingProxyType
from typing import Any, NamedTuple

import numpy as np

from .aircraft import (
    AircraftGeometry,
    assert_compatible_aircraft_geometries,
    morph_aircraft_points,
)


def _unit_interval_value(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    result = float(value)
    if not isfinite(result) or result < 0.0 or result > 1.0:
        raise ValueError(f"{name} must be finite and lie in [0, 1].")
    return result


@dataclass(frozen=True)
class PatchLifecycle:
    """A patch's participation profile between two endpoint layouts.

    source_weight and target_weight are dimensionless participation weights,
    not geometric scale factors. Use 0 for an absent/inactive endpoint and 1
    for full participation. Intermediate values are useful when explicitly
    partitioning a component across multiple canonical patches.

    The weight interpolates over [fade_start, fade_end] using either a linear
    ramp or a cubic smoothstep ramp. Outside that interval it is clamped to
    the corresponding endpoint weight.
    """

    patch_id: str
    source_weight: float = 1.0
    target_weight: float = 1.0
    fade_start: float = 0.0
    fade_end: float = 1.0
    easing: str = "smoothstep"

    def __post_init__(self) -> None:
        if not isinstance(self.patch_id, str) or not self.patch_id.strip():
            raise ValueError("patch_id must be a non-empty string.")
        if self.patch_id != self.patch_id.strip():
            raise ValueError("patch_id must not have surrounding whitespace.")

        for field_name in ("source_weight", "target_weight"):
            object.__setattr__(
                self,
                field_name,
                _unit_interval_value(getattr(self, field_name), field_name),
            )

        fade_start = _unit_interval_value(self.fade_start, "fade_start")
        fade_end = _unit_interval_value(self.fade_end, "fade_end")
        if fade_start >= fade_end:
            raise ValueError("fade_start must be smaller than fade_end.")
        object.__setattr__(self, "fade_start", fade_start)
        object.__setattr__(self, "fade_end", fade_end)

        if self.easing not in ("linear", "smoothstep"):
            raise ValueError("easing must be 'linear' or 'smoothstep'.")

    def weight(self, alpha: Any, *, xp: Any | None = None) -> Any:
        """Evaluate this patch's activation weight with NumPy or JAX arrays.

        Bounds on alpha should be enforced by the caller/optimizer. The
        progress variable is clipped to the lifecycle's fade interval, which
        keeps the profile bounded and is compatible with jax.numpy.
        """
        namespace = np if xp is None else xp
        progress = namespace.clip(
            (alpha - self.fade_start) / (self.fade_end - self.fade_start),
            0.0,
            1.0,
        )
        if self.easing == "smoothstep":
            progress = progress * progress * (3.0 - 2.0 * progress)
        return self.source_weight + (
            self.target_weight - self.source_weight
        ) * progress


@dataclass(frozen=True)
class TopologyTransition:
    """Fixed patch inventory plus an explicit lifecycle for every patch."""

    lifecycles: Mapping[str, PatchLifecycle]
    name: str = "topology-transition"

    def __post_init__(self) -> None:
        if not isinstance(self.lifecycles, Mapping):
            raise TypeError("lifecycles must map patch IDs to PatchLifecycle objects.")
        if not self.lifecycles:
            raise ValueError("A TopologyTransition must contain at least one lifecycle.")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string.")

        normalized: dict[str, PatchLifecycle] = {}
        for patch_id in sorted(self.lifecycles):
            lifecycle = self.lifecycles[patch_id]
            if not isinstance(lifecycle, PatchLifecycle):
                raise TypeError(f"Lifecycle {patch_id!r} must be a PatchLifecycle.")
            if patch_id != lifecycle.patch_id:
                raise ValueError(
                    f"Mapping key {patch_id!r} does not match "
                    f"PatchLifecycle.patch_id {lifecycle.patch_id!r}."
                )
            normalized[patch_id] = lifecycle
        object.__setattr__(self, "lifecycles", MappingProxyType(normalized))

    @property
    def patch_ids(self) -> tuple[str, ...]:
        """Return lifecycle patch IDs in deterministic order."""
        return tuple(self.lifecycles)


class TopologyMorphState(NamedTuple):
    """Differentiable geometry arrays and their per-patch participation."""

    points: Mapping[str, Any]
    activation_weights: Mapping[str, Any]


def assert_topology_transition_compatible(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    transition: TopologyTransition,
) -> None:
    """Validate endpoint geometry and the complete canonical patch inventory."""
    if not isinstance(transition, TopologyTransition):
        raise TypeError("transition must be a TopologyTransition.")
    assert_compatible_aircraft_geometries(aircraft_a, aircraft_b)

    geometry_ids = set(aircraft_a.patch_ids)
    lifecycle_ids = set(transition.patch_ids)
    if geometry_ids != lifecycle_ids:
        missing = sorted(geometry_ids - lifecycle_ids)
        extra = sorted(lifecycle_ids - geometry_ids)
        raise ValueError(
            "TopologyTransition must define exactly one lifecycle for every "
            f"canonical patch; missing={missing}, extra={extra}."
        )


def patch_activation_weights(
    transition: TopologyTransition,
    alpha: Any,
    *,
    xp: Any | None = None,
) -> dict[str, Any]:
    """Return patch participation weights at morph fraction alpha.

    Pass xp=jax.numpy from a traced objective. This function intentionally
    returns weights separately from point coordinates so callers cannot
    accidentally collapse or shrink geometry by multiplying its coordinates.
    """
    if not isinstance(transition, TopologyTransition):
        raise TypeError("transition must be a TopologyTransition.")
    return {
        patch_id: transition.lifecycles[patch_id].weight(alpha, xp=xp)
        for patch_id in transition.patch_ids
    }


def topology_aware_morph_aircraft_points(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    alpha: Any,
    transition: TopologyTransition,
    *,
    xp: Any | None = None,
) -> TopologyMorphState:
    """Morph the fixed canonical patches and evaluate their activation weights.

    Every canonical patch must have a valid SectionedSurface at both endpoints.
    If a physical component is absent at one endpoint, the caller must supply
    an explicit proxy/continuation surface for that endpoint. Geometry
    generation and the physical interpretation of split/merge correspondences
    remain explicit research inputs.
    """
    assert_topology_transition_compatible(aircraft_a, aircraft_b, transition)
    points = morph_aircraft_points(aircraft_a, aircraft_b, alpha, xp=xp)
    weights = patch_activation_weights(transition, alpha, xp=xp)
    return TopologyMorphState(points=points, activation_weights=weights)


__all__ = [
    "PatchLifecycle",
    "TopologyMorphState",
    "TopologyTransition",
    "assert_topology_transition_compatible",
    "patch_activation_weights",
    "topology_aware_morph_aircraft_points",
]
