"""Alpha-dependent control-surface shape modes for whole-vehicle morphs.

A control command may act on different physical components at the two layout
endpoints. This module obtains endpoint displacement bases from the pinned
RCAIDE geometry importer and interpolates those bases with the morph fraction.
The result is a local linearization about the vehicles' current control
deflections, not an exact finite-angle hinge solver.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any
from collections.abc import Sequence

import numpy as np

from ..adapters.rcaide_vehicle import rcaide_vehicle_to_vlm_geometry
from ..geometry.aircraft import AircraftGeometry
from .whole_vehicle_transition import (
    WholeVehicleTransition,
    align_737_bwb_whole_vehicle,
)


def _items(container: Any):
    return container.values() if isinstance(container, Mapping) else container


def _find_tag(container: Any, tag: str, kind: str):
    matches = [
        item for item in _items(container)
        if getattr(item, "tag", None) == tag
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one {kind} tagged {tag!r}; found {len(matches)}."
        )
    return matches[0]


def _set_control_deflection(vehicle: Any, wing_tag: str, control_tag: str, value: float) -> None:
    wing = _find_tag(vehicle.wings, wing_tag, "wing")
    control = _find_tag(wing.control_surfaces, control_tag, "control surface")
    control.deflection = float(value)




def _replace_control_surface_with_elevon(vehicle: Any, wing_tag: str, control_tag: str) -> None:
    """Reinterpret one symmetric BWB aileron as an elevon on a private copy."""
    try:
        from RCAIDE.Library.Components.Wings.Control_Surfaces import Elevon
    except ImportError as error:
        raise ImportError(
            "RCAIDE's Elevon component is required for symmetric BWB pitch-control mapping."
        ) from error
    wing = _find_tag(vehicle.wings, wing_tag, "BWB wing")
    original = _find_tag(
        wing.control_surfaces, control_tag, "BWB control surface"
    )
    elevon = Elevon()
    if isinstance(original, Mapping):
        for key, value in original.items():
            elevon[key] = deepcopy(value)
    else:
        for key, value in vars(original).items():
            setattr(elevon, key, deepcopy(value))
    elevon.tag = control_tag
    elevon.sign_duplicate = 1.0
    elevon.secondary_deflection = 0.0
    wing.control_surfaces[control_tag] = elevon

def _import_pair(vehicle_a, vehicle_b, n_spanwise_panels, n_chordwise_panels, cosine_spacing):
    geometry_a = rcaide_vehicle_to_vlm_geometry(
        vehicle_a, n_spanwise_panels, n_chordwise_panels,
        cosine_spacing=cosine_spacing,
    )
    geometry_b = rcaide_vehicle_to_vlm_geometry(
        vehicle_b, n_spanwise_panels, n_chordwise_panels,
        cosine_spacing=cosine_spacing,
    )
    return align_737_bwb_whole_vehicle(geometry_a, geometry_b)


def _assert_same_reference_geometry(candidate: WholeVehicleTransition, reference: WholeVehicleTransition) -> None:
    for endpoint in ("source", "target"):
        current = getattr(candidate, endpoint)
        expected = getattr(reference, endpoint)
        if set(current.patch_ids) != set(expected.patch_ids):
            raise ValueError(f"{endpoint} patch inventory differs from the reference transition.")
        for patch_id in expected.patch_ids:
            actual_surface = current.patches[patch_id].surface
            expected_surface = expected.patches[patch_id].surface
            if actual_surface.points.shape != expected_surface.points.shape:
                raise ValueError(f"{endpoint} grid for {patch_id!r} differs from the reference transition.")
            if not np.allclose(
                actual_surface.points, expected_surface.points,
                rtol=0.0, atol=1.0e-10,
            ):
                raise ValueError(
                    f"{endpoint} baseline geometry for {patch_id!r} does not match "
                    "the supplied WholeVehicleTransition."
                )


@dataclass(frozen=True)
class ControlSurfaceMorphBasis:
    """A control mode with distinct source/target displacement bases.

    Each mapping value has shape (n_modes, n_span, n_curve, 3). Calling the
    object with (alpha, xp) returns the alpha-interpolated basis mapping
    expected by MorphOptimizationProblem.shape_mode_provider.
    """

    source_modes: Mapping[str, Any]
    target_modes: Mapping[str, Any]
    name: str = "control-surface"
    perturbation_radians: float = np.deg2rad(1.0)
    source_wing_tag: str = "horizontal_stabilizer"
    target_wing_tag: str = "main_wing"
    control_surface_tag: str = "elevator"
    target_control_surface_tags: tuple[str, ...] = ("elevator",)
    target_elevon_tags: tuple[str, ...] = ()
    target_control_sign: float = 1.0
    target_control_surface_weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source_modes, Mapping) or not isinstance(self.target_modes, Mapping):
            raise TypeError("source_modes and target_modes must be patch mappings.")
        if not self.source_modes or set(self.source_modes) != set(self.target_modes):
            raise ValueError("Source and target mode mappings must contain the same non-empty patch IDs.")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string.")
        target_tags = tuple(self.target_control_surface_tags)
        if (
            not target_tags
            or any(not isinstance(tag, str) or not tag.strip() for tag in target_tags)
            or len(set(target_tags)) != len(target_tags)
        ):
            raise ValueError("target_control_surface_tags must be unique non-empty strings.")
        perturbation = float(self.perturbation_radians)
        if not np.isfinite(perturbation) or perturbation <= 0.0:
            raise ValueError("perturbation_radians must be finite and positive.")

        source, target = {}, {}
        mode_counts = set()
        for patch_id in sorted(self.source_modes):
            a = np.asarray(self.source_modes[patch_id], dtype=float)
            b = np.asarray(self.target_modes[patch_id], dtype=float)
            if a.ndim != 4 or b.shape != a.shape or a.shape[-1] != 3 or a.shape[0] < 1:
                raise ValueError(
                    f"Mode arrays for {patch_id!r} must share shape "
                    "(n_modes, n_span, n_curve, 3)."
                )
            if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
                raise ValueError(f"Mode arrays for {patch_id!r} must be finite.")
            mode_counts.add(a.shape[0])
            a, b = np.array(a, copy=True), np.array(b, copy=True)
            a.setflags(write=False)
            b.setflags(write=False)
            source[patch_id], target[patch_id] = a, b
        if len(mode_counts) != 1:
            raise ValueError("Every patch must contain the same number of control modes.")

        object.__setattr__(self, "source_modes", MappingProxyType(source))
        object.__setattr__(self, "target_modes", MappingProxyType(target))
        object.__setattr__(self, "perturbation_radians", perturbation)
        elevon_tags = tuple(self.target_elevon_tags)
        if any(tag not in target_tags for tag in elevon_tags):
            raise ValueError("target_elevon_tags must be a subset of target_control_surface_tags.")
        control_sign = float(self.target_control_sign)
        if control_sign not in (-1.0, 1.0):
            raise ValueError("target_control_sign must be either -1.0 or +1.0.")
        raw_weights = self.target_control_surface_weights
        if raw_weights is None:
            control_weights = (1.0,) * len(target_tags)
        else:
            control_weights = tuple(float(value) for value in raw_weights)
            if (
                len(control_weights) != len(target_tags)
                or not np.all(np.isfinite(control_weights))
                or any(abs(value) > 1.0 + 1.0e-12 for value in control_weights)
            ):
                raise ValueError(
                    "target_control_surface_weights must contain one finite value in [-1, 1] per target surface."
                )
        object.__setattr__(self, "target_control_surface_tags", target_tags)
        object.__setattr__(self, "target_elevon_tags", elevon_tags)
        object.__setattr__(self, "target_control_sign", control_sign)
        object.__setattr__(self, "target_control_surface_weights", control_weights)

    @property
    def patch_ids(self) -> tuple[str, ...]:
        return tuple(self.source_modes)

    @property
    def n_modes(self) -> int:
        return next(iter(self.source_modes.values())).shape[0]

    def __call__(self, alpha: Any, xp: Any) -> dict[str, Any]:
        value = xp.asarray(alpha)
        return {
            patch_id: (
                (1.0 - value) * xp.asarray(self.source_modes[patch_id])
                + value * xp.asarray(self.target_modes[patch_id])
            )
            for patch_id in self.patch_ids
        }


def build_737_bwb_elevator_morph_basis(
    vehicle_737: Any,
    vehicle_bwb: Any,
    reference_transition: WholeVehicleTransition,
    *,
    source_wing_tag: str = "horizontal_stabilizer",
    target_wing_tag: str = "main_wing",
    control_surface_tag: str = "elevator",
    target_control_surface_tags: Sequence[str] | None = None,
    target_elevon_tags: Sequence[str] = (),
    target_control_sign: float = 1.0,
    target_control_surface_weights: Sequence[float] | None = None,
    perturbation_degrees: float = 1.0,
    n_spanwise_panels: int = 8,
    n_chordwise_panels: int = 4,
    cosine_spacing: bool = True,
) -> ControlSurfaceMorphBasis:
    """Build a pitch-control basis from 737 tail elevator to BWB pitch surfaces.

    The BWB can use its aileron hinge as a symmetric elevon. Pass
    target_control_surface_tags=("elevator", "aileron") and
    target_elevon_tags=("aileron",) to combine its inboard elevator with the
    outboard aileron operated in symmetric pitch mode. The aileron is converted
    to RCAIDE's native Elevon component on private vehicle copies, preserving
    its planform and hinge geometry while changing duplicate-side deflection
    from differential to synchronized. Input vehicles are never mutated.
    """
    if not isinstance(reference_transition, WholeVehicleTransition):
        raise TypeError("reference_transition must be a WholeVehicleTransition.")
    delta_degrees = float(perturbation_degrees)
    if not np.isfinite(delta_degrees) or delta_degrees <= 0.0:
        raise ValueError("perturbation_degrees must be finite and positive.")
    if (
        isinstance(n_spanwise_panels, bool)
        or int(n_spanwise_panels) != n_spanwise_panels
        or n_spanwise_panels < 1
        or isinstance(n_chordwise_panels, bool)
        or int(n_chordwise_panels) != n_chordwise_panels
        or n_chordwise_panels < 1
    ):
        raise ValueError("VLM panel counts must be positive integers.")

    target_tags = (
        (control_surface_tag,)
        if target_control_surface_tags is None
        else tuple(target_control_surface_tags)
    )
    if (
        not target_tags
        or any(not isinstance(tag, str) or not tag.strip() for tag in target_tags)
        or len(set(target_tags)) != len(target_tags)
    ):
        raise ValueError("target_control_surface_tags must be unique non-empty strings.")
    elevon_tags = tuple(target_elevon_tags)
    if (
        any(not isinstance(tag, str) or not tag.strip() for tag in elevon_tags)
        or len(set(elevon_tags)) != len(elevon_tags)
        or any(tag not in target_tags for tag in elevon_tags)
    ):
        raise ValueError("target_elevon_tags must be a unique subset of target_control_surface_tags.")
    target_sign = float(target_control_sign)
    if target_sign not in (-1.0, 1.0):
        raise ValueError("target_control_sign must be either -1.0 or +1.0.")
    if target_control_surface_weights is None:
        target_weights = (1.0,) * len(target_tags)
    else:
        target_weights = tuple(float(value) for value in target_control_surface_weights)
        if (
            len(target_weights) != len(target_tags)
            or not np.all(np.isfinite(target_weights))
            or any(abs(value) > 1.0 + 1.0e-12 for value in target_weights)
        ):
            raise ValueError(
                "target_control_surface_weights must contain one finite value in [-1, 1] per target surface."
            )
    source_control = _find_tag(
        _find_tag(vehicle_737.wings, source_wing_tag, "737 wing").control_surfaces,
        control_surface_tag, "737 control surface",
    )
    target_wing = _find_tag(vehicle_bwb.wings, target_wing_tag, "BWB wing")
    target_controls = [
        _find_tag(target_wing.control_surfaces, tag, "BWB control surface")
        for tag in target_tags
    ]
    source_baseline = float(source_control.deflection)
    target_baselines = {
        tag: float(control.deflection)
        for tag, control in zip(target_tags, target_controls)
    }
    delta = np.deg2rad(delta_degrees)

    base_pair = _import_pair(
        vehicle_737, vehicle_bwb, n_spanwise_panels,
        n_chordwise_panels, cosine_spacing,
    )
    _assert_same_reference_geometry(base_pair, reference_transition)

    pairs = {}
    for sign, suffix in ((1.0, "plus"), (-1.0, "minus")):
        vehicle_a = deepcopy(vehicle_737)
        vehicle_b = deepcopy(vehicle_bwb)
        _set_control_deflection(
            vehicle_a, source_wing_tag, control_surface_tag,
            source_baseline + sign * delta,
        )
        for target_tag in elevon_tags:
            _replace_control_surface_with_elevon(
                vehicle_b, target_wing_tag, target_tag
            )
        for target_tag, target_weight in zip(target_tags, target_weights):
            _set_control_deflection(
                vehicle_b, target_wing_tag, target_tag,
                target_baselines[target_tag] + sign * target_sign * target_weight * delta,
            )
        pairs[suffix] = _import_pair(
            vehicle_a, vehicle_b, n_spanwise_panels,
            n_chordwise_panels, cosine_spacing,
        )

    plus, minus = pairs["plus"], pairs["minus"]
    source_modes, target_modes = {}, {}
    denominator = 2.0 * delta
    for patch_id in reference_transition.source.patch_ids:
        for endpoint, output in (("source", source_modes), ("target", target_modes)):
            plus_surface = getattr(plus, endpoint).patches[patch_id].surface
            minus_surface = getattr(minus, endpoint).patches[patch_id].surface
            reference_surface = getattr(reference_transition, endpoint).patches[patch_id].surface
            if (
                plus_surface.points.shape != reference_surface.points.shape
                or minus_surface.points.shape != reference_surface.points.shape
            ):
                raise ValueError(f"Control perturbation changed the fixed grid for {patch_id!r}.")
            derivative = (plus_surface.points - minus_surface.points) / denominator
            output[patch_id] = derivative[None, :, :, :]

    return ControlSurfaceMorphBasis(
        source_modes=source_modes,
        target_modes=target_modes,
        name=f"{source_wing_tag}.{control_surface_tag}->{target_wing_tag}.{'+'.join(target_tags)}",
        perturbation_radians=delta,
        source_wing_tag=source_wing_tag,
        target_wing_tag=target_wing_tag,
        control_surface_tag="+".join(target_tags),
        target_control_surface_tags=target_tags,
        target_elevon_tags=elevon_tags,
        target_control_sign=target_sign,
        target_control_surface_weights=target_weights,
    )


__all__ = [
    "ControlSurfaceMorphBasis",
    "build_737_bwb_elevator_morph_basis",
]
