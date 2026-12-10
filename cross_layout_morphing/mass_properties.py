"""Layout-dependent component mass, CG and inertia aggregation.

This module is deliberately independent of RCAIDE's weight-regression models.
It aggregates an explicit component mass ledger and can write the resulting
vehicle-level properties before Mission setup. It does not infer structural
mass from VLM camber sheets or replace a validated component weight buildup.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np


def _vector3(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.size != 3 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain exactly three finite values.")
    return array.reshape(3)


def _tensor3(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (3, 3) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite 3x3 tensor.")
    if not np.allclose(array, array.T, rtol=1e-10, atol=1e-10):
        raise ValueError(f"{name} must be symmetric.")
    return 0.5 * (array + array.T)


@dataclass(frozen=True)
class MassElement:
    """One physical component's mass, CG and centroidal inertia in body axes."""

    component_id: str
    mass: float
    center_of_gravity: tuple[float, float, float]
    inertia_tensor: tuple[tuple[float, float, float], ...] = (
        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    )

    def __post_init__(self) -> None:
        if not isinstance(self.component_id, str) or not self.component_id.strip():
            raise ValueError("component_id must be a non-empty string.")
        mass = float(self.mass)
        if not np.isfinite(mass) or mass < 0.0:
            raise ValueError("mass must be finite and non-negative.")
        cg = _vector3(self.center_of_gravity, "center_of_gravity")
        tensor = _tensor3(self.inertia_tensor, "inertia_tensor")
        eigenvalues = np.linalg.eigvalsh(tensor)
        if np.min(eigenvalues) < -1e-9:
            raise ValueError("inertia_tensor must be positive semidefinite.")
        object.__setattr__(self, "mass", mass)
        object.__setattr__(self, "center_of_gravity", tuple(float(x) for x in cg))
        object.__setattr__(self, "inertia_tensor", tuple(tuple(float(x) for x in row) for row in tensor))


@dataclass(frozen=True)
class VehicleMassProperties:
    """Aggregated vehicle mass properties about its total CG."""

    mass: float
    center_of_gravity: tuple[float, float, float]
    inertia_tensor: tuple[tuple[float, float, float], ...]
    component_masses: Mapping[str, float]

    def __post_init__(self) -> None:
        tensor = _tensor3(self.inertia_tensor, "inertia_tensor")
        object.__setattr__(self, "inertia_tensor", tuple(tuple(float(x) for x in row) for row in tensor))
        object.__setattr__(self, "component_masses", MappingProxyType(dict(self.component_masses)))


def aggregate_mass_properties(elements: Iterable[MassElement]) -> VehicleMassProperties:
    """Aggregate a component ledger using the parallel-axis theorem."""
    items = tuple(elements)
    if not items:
        raise ValueError("At least one mass element is required.")
    ids = [item.component_id for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("component_id values must be unique.")
    total_mass = float(sum(item.mass for item in items))
    if total_mass <= 0.0:
        raise ValueError("Total vehicle mass must be positive.")
    first_moment = sum(
        (item.mass * np.asarray(item.center_of_gravity) for item in items),
        start=np.zeros(3),
    )
    cg = first_moment / total_mass
    inertia = np.zeros((3, 3))
    identity = np.eye(3)
    for item in items:
        local = np.asarray(item.inertia_tensor, dtype=float)
        offset = np.asarray(item.center_of_gravity) - cg
        inertia += local + item.mass * (
            float(np.dot(offset, offset)) * identity - np.outer(offset, offset)
        )
    if np.min(np.linalg.eigvalsh(inertia)) < -1e-8:
        raise ValueError("Aggregated inertia tensor is not positive semidefinite.")
    return VehicleMassProperties(
        mass=total_mass,
        center_of_gravity=tuple(float(x) for x in cg),
        inertia_tensor=tuple(tuple(float(x) for x in row) for row in inertia),
        component_masses={item.component_id: item.mass for item in items},
    )


def interpolate_mass_ledgers(
    source: Iterable[MassElement],
    target: Iterable[MassElement],
    fraction: float,
) -> tuple[MassElement, ...]:
    """Interpolate mass and component CG by stable ID, allowing topology fade-in/out.

    Components absent at one endpoint are treated as zero-mass elements at the
    present endpoint's CG and centroidal inertia. This gives a continuous
    screening ledger; the caller must supply physically justified endpoint
    component masses and must not interpret it as a structural sizing method.
    """
    value = float(fraction)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("fraction must be finite and lie in [0, 1].")
    left = {item.component_id: item for item in source}
    right = {item.component_id: item for item in target}
    if not left and not right:
        raise ValueError("At least one endpoint ledger must be non-empty.")
    result = []
    for key in sorted(set(left) | set(right)):
        a, b = left.get(key), right.get(key)
        anchor = a if a is not None else b
        assert anchor is not None
        mass_a = a.mass if a is not None else 0.0
        mass_b = b.mass if b is not None else 0.0
        cg_a = np.asarray(a.center_of_gravity if a is not None else anchor.center_of_gravity)
        cg_b = np.asarray(b.center_of_gravity if b is not None else anchor.center_of_gravity)
        i_a = np.asarray(a.inertia_tensor if a is not None else anchor.inertia_tensor)
        i_b = np.asarray(b.inertia_tensor if b is not None else anchor.inertia_tensor)
        mass = (1.0 - value) * mass_a + value * mass_b
        cg = (1.0 - value) * cg_a + value * cg_b
        inertia = (1.0 - value) * i_a + value * i_b
        result.append(MassElement(
            component_id=key,
            mass=mass,
            center_of_gravity=tuple(cg),
            inertia_tensor=tuple(tuple(row) for row in inertia),
        ))
    return tuple(result)


def preserve_vehicle_mass_properties(weights_analysis: Any) -> Any:
    """Prevent RCAIDE weight preprocessing from overwriting prescribed CG/MOI.

    Call this on the segment's RCAIDE weights analysis before Mission
    initialization when the vehicle is populated from a validated component
    ledger. Other weight-analysis settings, including weight buildup and fuel
    handling, are left unchanged.
    """
    if not hasattr(weights_analysis, "settings"):
        raise TypeError("weights_analysis must expose RCAIDE settings.")
    settings = weights_analysis.settings
    required = ("run_center_of_gravity_analysis", "run_moments_of_inertia_analysis")
    missing = [name for name in required if not hasattr(settings, name)]
    if missing:
        raise TypeError(f"weights_analysis.settings is missing required fields: {missing}.")
    settings.run_center_of_gravity_analysis = False
    settings.run_moments_of_inertia_analysis = False
    return weights_analysis


def apply_mass_properties_to_vehicle(
    vehicle: Any,
    properties: VehicleMassProperties,
    *,
    set_takeoff_mass: bool = True,
) -> Any:
    """Write ledger-derived CG and inertia to an RCAIDE Vehicle.

    For Mission use, configure the native weights analysis not to overwrite
    the prescribed CG/MOI. In RCAIDE this corresponds to disabling
    run_center_of_gravity_analysis and run_moments_of_inertia_analysis.
    Weight buildup may still be enabled separately; this helper does not
    replace MTOW, OEW, fuel or payload sizing.
    """
    if not hasattr(vehicle, "mass_properties"):
        raise TypeError("vehicle must expose RCAIDE mass_properties.")
    mp = vehicle.mass_properties
    mp.center_of_gravity = np.asarray(properties.center_of_gravity, dtype=float).reshape(1, 3)
    if not hasattr(mp, "moments_of_inertia") or not hasattr(mp.moments_of_inertia, "tensor"):
        raise TypeError("vehicle.mass_properties must expose moments_of_inertia.tensor.")
    mp.moments_of_inertia.tensor = np.asarray(properties.inertia_tensor, dtype=float)
    if set_takeoff_mass:
        mp.takeoff = float(properties.mass)
    return vehicle


__all__ = [
    "MassElement",
    "VehicleMassProperties",
    "aggregate_mass_properties",
    "apply_mass_properties_to_vehicle",
    "interpolate_mass_ledgers",
    "preserve_vehicle_mass_properties",
]
