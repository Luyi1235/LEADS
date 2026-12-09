"""A complete RCAIDE screening vehicle for the 737-to-BWB transition region.

This is intentionally a hybrid mission model, not a claim that the VLM
camber-sheet morph has become a validated full-thickness BWB OML. It retains
the 737 fuselage, propulsion, landing gear and vertical tail; interpolates the
main-wing planform toward the BWB reference; and reduces the horizontal-tail
area with the transition fraction. It provides a real RCAIDE Vehicle for
mission/weight/stability screening while the full-OML topology builder is
developed separately.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np


def build_planform_transition_vehicle(
    vehicle_737: Any,
    vehicle_bwb: Any,
    fraction: float = 0.5,
    *,
    minimum_tail_area_fraction: float = 0.15,
) -> Any:
    """Build an intermediate native vehicle from the two RCAIDE reference vehicles.

    The transition is restricted to 0 < fraction < 1. Main-wing span, root
    chord, sweep and thickness ratio are interpolated; the 737's segmented
    chord distribution, fuselage, propulsion and fuel-tank topology are
    retained. Horizontal-tail planform area scales approximately with
    (1 - fraction). Reference area and principal mass limits are interpolated
    where both endpoints provide the corresponding values. Mission analyses
    should preserve the 737 tank capacity instead of extrapolating tank volume
    from the expanded screening wing.
    """
    value = float(fraction)
    tail_floor = float(minimum_tail_area_fraction)
    if not np.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError("fraction must be finite and lie strictly between 0 and 1.")
    if not np.isfinite(tail_floor) or not 0.0 < tail_floor <= 1.0:
        raise ValueError("minimum_tail_area_fraction must lie in (0, 1].")

    from RCAIDE.Library.Methods.Geometry.Planform.wing_planform import wing_planform

    vehicle = deepcopy(vehicle_737)
    wing = vehicle.wings["main_wing"]
    target_wing = vehicle_bwb.wings["main_wing"]

    for name in ("spans.projected", "chords.root", "sweeps.quarter_chord", "thickness_to_chord"):
        source_value = float(_path(vehicle_737.wings["main_wing"], name))
        target_value = float(_path(target_wing, name))
        _set_path(wing, name, (1.0 - value) * source_value + value * target_value)

    sweep_delta = value * (
        float(target_wing.sweeps.quarter_chord)
        - float(vehicle_737.wings["main_wing"].sweeps.quarter_chord)
    )
    for segment in wing.segments:
        if segment.sweeps.quarter_chord is not None:
            segment.sweeps.quarter_chord = float(segment.sweeps.quarter_chord) + sweep_delta
    wing_planform(wing)

    tail = vehicle.wings["horizontal_stabilizer"]
    tail_scale = np.sqrt(max(1.0 - value, tail_floor))
    tail.spans.projected = float(tail.spans.projected) * tail_scale
    tail.chords.root = float(tail.chords.root) * tail_scale
    wing_planform(tail)

    vehicle.reference_area = (
        (1.0 - value) * float(vehicle_737.reference_area)
        + value * float(vehicle_bwb.reference_area)
    )
    vehicle.tag = f"LEADS_737_BWB_transition_{value:.3f}"

    source_mp = vehicle_737.mass_properties
    target_mp = vehicle_bwb.mass_properties
    for field in ("max_takeoff", "takeoff", "max_payload", "max_zero_fuel", "max_fuel"):
        source_value = getattr(source_mp, field, None)
        target_value = getattr(target_mp, field, None)
        if source_value is not None and target_value is not None:
            a, b = float(source_value), float(target_value)
            if np.isfinite(a) and np.isfinite(b):
                setattr(vehicle.mass_properties, field, (1.0 - value) * a + value * b)

    source_cg = np.asarray(source_mp.center_of_gravity, dtype=float).reshape(-1, 3)[0]
    target_cg = np.asarray(target_mp.center_of_gravity, dtype=float).reshape(-1, 3)[0]
    vehicle.mass_properties.center_of_gravity = (
        (1.0 - value) * source_cg + value * target_cg
    ).reshape(1, 3).tolist()

    source_mach = float(vehicle_737.flight_envelope.design_mach_number)
    target_mach = float(vehicle_bwb.flight_envelope.design_mach_number)
    vehicle.flight_envelope.design_mach_number = (
        (1.0 - value) * source_mach + value * target_mach
    )
    return vehicle


def _path(value: Any, path: str) -> Any:
    current = value
    for key in path.split("."):
        current = getattr(current, key)
    return current


def _set_path(value: Any, path: str, item: Any) -> None:
    keys = path.split(".")
    current = value
    for key in keys[:-1]:
        current = getattr(current, key)
    setattr(current, keys[-1], item)


__all__ = ["build_planform_transition_vehicle"]
