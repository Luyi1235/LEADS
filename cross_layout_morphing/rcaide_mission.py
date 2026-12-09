"""Native RCAIDE mission builders and trim/stability metric extraction.

The first integrated mission model is a standardized, single-segment cruise
mission. Throttle and pitch angle close axial/vertical force equilibrium.
Elevator deflection is an outer design variable and the remaining pitching
moment coefficient is exposed as an equality constraint in JointDesignProblem.
This keeps aerodynamic trim inside the mission optimization loop.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def _finite_array(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values.")
    return array


def _propulsor_tags(vehicle: Any) -> list[str]:
    tags: list[str] = []
    for network in vehicle.networks:
        for propulsor in network.propulsors:
            tag = getattr(propulsor, "tag", None)
            if not isinstance(tag, str) or not tag:
                raise ValueError("Every mission propulsor must have a non-empty tag.")
            tags.append(tag)
    if not tags:
        raise ValueError("The vehicle has no propulsors for the cruise mission.")
    if len(set(tags)) != len(tags):
        raise ValueError("Propulsor tags must be unique across the vehicle.")
    return tags


def build_vehicle_analyses(
    vehicle: Any,
    *,
    layout: str,
    mach: float = 0.78,
    spanwise_panels: int = 12,
    chordwise_panels: int = 4,
    compute_center_of_gravity: bool = True,
) -> Any:
    """Create native RCAIDE geometry, weights, VLM, stability, energy and atmosphere analyses."""
    if not isinstance(layout, str) or not layout.strip():
        raise ValueError("layout must be a non-empty string.")
    if not np.isfinite(mach) or mach <= 0.0:
        raise ValueError("mach must be finite and positive.")
    if isinstance(spanwise_panels, bool) or int(spanwise_panels) != spanwise_panels or spanwise_panels < 2:
        raise ValueError("spanwise_panels must be an integer >= 2.")
    if isinstance(chordwise_panels, bool) or int(chordwise_panels) != chordwise_panels or chordwise_panels < 1:
        raise ValueError("chordwise_panels must be a positive integer.")
    if not isinstance(compute_center_of_gravity, bool):
        raise TypeError("compute_center_of_gravity must be boolean.")

    try:
        import RCAIDE
    except ImportError as error:
        raise ImportError(
            "build_vehicle_analyses requires the pinned RCAIDE_LEADS submodule on PYTHONPATH."
        ) from error

    analysis = RCAIDE.Framework.Analyses.Vehicle()
    analysis.vehicle = vehicle

    geometry = RCAIDE.Framework.Analyses.Geometry.Geometry()
    geometry.settings.update_max_fuel = True
    analysis.append(geometry)

    if layout.lower() in ("bwb", "blended_wing_body"):
        weights = RCAIDE.Framework.Analyses.Weights.Conventional_BWB()
    else:
        weights = RCAIDE.Framework.Analyses.Weights.Conventional_Transport()
    weights.settings.FLOPS.fidelity = "Simple"
    weights.settings.run_center_of_gravity_analysis = compute_center_of_gravity
    weights.settings.run_moments_of_inertia_analysis = False
    analysis.append(weights)

    aerodynamics = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method()
    aerodynamics.settings.number_of_spanwise_panels = int(spanwise_panels)
    aerodynamics.settings.number_of_chordwise_panels = int(chordwise_panels)
    aerodynamics.training.Mach = np.asarray([mach], dtype=float)
    aerodynamics.training.angle_of_attack = np.deg2rad(
        np.asarray([-4.0, 0.0, 4.0, 8.0, 12.0], dtype=float)
    )
    analysis.append(aerodynamics)

    stability = RCAIDE.Framework.Analyses.Stability.Vortex_Lattice_Method()
    stability.settings.number_of_spanwise_vortices = int(spanwise_panels)
    stability.settings.number_of_chordwise_vortices = int(chordwise_panels)
    stability.training.Mach = np.asarray([mach], dtype=float)
    analysis.append(stability)

    energy = RCAIDE.Framework.Analyses.Energy.Energy()
    analysis.append(energy)
    planet = RCAIDE.Framework.Analyses.Planets.Earth()
    analysis.append(planet)
    atmosphere = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976()
    analysis.append(atmosphere)
    return analysis


def set_control_surface_deflection(
    vehicle: Any,
    *,
    surface_tag: str,
    deflection_radians: float,
    wing_tag: str | None = None,
) -> None:
    """Set a physical RCAIDE control-surface command on the selected vehicle."""
    if not isinstance(surface_tag, str) or not surface_tag:
        raise ValueError("surface_tag must be a non-empty string.")
    value = float(deflection_radians)
    if not np.isfinite(value):
        raise ValueError("deflection_radians must be finite.")
    matches = []
    for wing in vehicle.wings:
        if wing_tag is not None and getattr(wing, "tag", None) != wing_tag:
            continue
        for surface in wing.control_surfaces:
            if getattr(surface, "tag", None) == surface_tag:
                matches.append(surface)
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one control surface {surface_tag!r}; found {len(matches)}."
        )
    matches[0].deflection = value


def build_trim_constrained_cruise_mission(
    vehicle: Any,
    analyses: Any,
    *,
    altitude: float,
    air_speed: float,
    distance: float,
    solver_tolerance: float = 1.0e-8,
    number_of_control_points: int = 3,
    mission_tag: str = "cruise_mission",
) -> Any:
    """Build a native cruise segment with force trim and an outer pitch-moment constraint.

    The mission solver controls throttle and pitch angle to close force_x and
    force_z. Elevator remains at the design-vector value; moment_y is therefore
    not consumed as an inner solver residual. The signed VLM pitching-moment
    coefficient is extracted afterwards and imposed as an equality constraint
    by JointDesignProblem.
    """
    scalars = np.asarray([altitude, air_speed, distance, solver_tolerance], dtype=float)
    if not np.all(np.isfinite(scalars)) or np.any(scalars[:3] <= 0.0):
        raise ValueError("altitude, air_speed and distance must be finite and positive.")
    if solver_tolerance <= 0.0:
        raise ValueError("solver_tolerance must be positive.")
    if isinstance(number_of_control_points, bool) or int(number_of_control_points) != number_of_control_points or number_of_control_points < 2:
        raise ValueError("number_of_control_points must be an integer >= 2.")
    if not isinstance(mission_tag, str) or not mission_tag:
        raise ValueError("mission_tag must be a non-empty string.")

    try:
        import RCAIDE
    except ImportError as error:
        raise ImportError(
            "build_trim_constrained_cruise_mission requires the pinned RCAIDE_LEADS submodule."
        ) from error

    mission = RCAIDE.Framework.Mission.Sequential_Segments()
    mission.tag = mission_tag
    segments = RCAIDE.Framework.Mission.Segments
    base_segment = segments.Segment()
    base_segment.state.numerics.number_of_control_points = int(number_of_control_points)
    base_segment.state.numerics.mission_solver.type = "root_finder"
    base_segment.state.numerics.mission_solver.tolerance = float(solver_tolerance)

    segment = segments.Cruise.Constant_Speed_Constant_Altitude(base_segment)
    segment.tag = "cruise"
    segment.analyses.extend(analyses)
    segment.altitude = float(altitude)
    segment.air_speed = float(air_speed)
    segment.distance = float(distance)

    segment.flight_dynamics.force_x = True
    segment.flight_dynamics.force_z = True
    segment.flight_dynamics.moment_y = False

    segment.assigned_control_variables.throttle.active = True
    segment.assigned_control_variables.throttle.assigned_propulsors = [
        _propulsor_tags(vehicle)
    ]
    segment.assigned_control_variables.pitch_angle.active = True
    segment.assigned_control_variables.elevator_deflection.active = False

    mission.append_segment(segment)
    return mission


def extract_cruise_mission_metrics(
    mission_result: Any,
    vehicle: Any,
    design: Any = None,
    *,
    segment_tag: str = "cruise",
) -> dict[str, float]:
    """Extract mission fuel, weight, CG, trim, control and static-margin outputs."""
    del design
    segment = mission_result.segments[segment_tag]
    conditions = segment.conditions

    mass = _finite_array(
        conditions.weights.vehicle.mass, "conditions.weights.vehicle.mass"
    ).reshape(-1)
    if mass.size < 2:
        raise ValueError("Cruise mission must contain at least two mass control points.")
    cg = _finite_array(
        conditions.weights.vehicle.global_center_of_gravity,
        "conditions.weights.vehicle.global_center_of_gravity",
    ).reshape((-1, 3))
    static_margin = _finite_array(
        conditions.static_stability.static_margin,
        "conditions.static_stability.static_margin",
    ).reshape(-1)
    neutral_point = _finite_array(
        conditions.static_stability.neutral_point,
        "conditions.static_stability.neutral_point",
    ).reshape(-1)
    cm = _finite_array(
        conditions.static_stability.coefficients.M,
        "conditions.static_stability.coefficients.M",
    ).reshape(-1)
    elevator = _finite_array(
        conditions.control_surfaces.elevator.deflection,
        "conditions.control_surfaces.elevator.deflection",
    ).reshape(-1)
    force_x = _finite_array(
        segment.state.residuals.mission.force_x,
        "segment.state.residuals.mission.force_x",
    ).reshape(-1)
    force_z = _finite_array(
        segment.state.residuals.mission.force_z,
        "segment.state.residuals.mission.force_z",
    ).reshape(-1)
    aircraft_range = _finite_array(
        conditions.frames.inertial.aircraft_range,
        "conditions.frames.inertial.aircraft_range",
    ).reshape(-1)

    outputs = {
        "fuel_burn": float(mass[0] - mass[-1]),
        "takeoff_mass": float(mass[0]),
        "landing_mass": float(mass[-1]),
        "cg_x_initial": float(cg[0, 0]),
        "cg_x_final": float(cg[-1, 0]),
        "cg_x_mean": float(np.mean(cg[:, 0])),
        "cg_x_drift": float(cg[-1, 0] - cg[0, 0]),
        "neutral_point_x": float(np.mean(neutral_point)),
        "static_margin_min": float(np.min(static_margin)),
        "pitch_moment_coefficient": float(np.mean(cm)),
        "pitch_moment_coefficient_abs_max": float(np.max(np.abs(cm))),
        "lift_trim_residual": float(np.mean(force_z)),
        "axial_force_residual": float(np.mean(force_x)),
        "elevator_deflection_rad": float(np.mean(elevator)),
        "elevator_deflection_max": float(np.max(np.abs(elevator))),
        "range": float(aircraft_range[-1]),
    }

    mass_properties = vehicle.mass_properties
    for source_name, output_name in (
        ("payload", "payload_mass"),
        ("operating_empty", "operating_empty_mass"),
        ("max_takeoff", "max_takeoff_mass"),
        ("max_payload", "max_payload_mass"),
        ("max_fuel", "max_fuel_mass"),
    ):
        value = getattr(mass_properties, source_name, None)
        if value is not None:
            scalar = np.asarray(value, dtype=float)
            if scalar.shape == () and np.isfinite(float(scalar)):
                outputs[output_name] = float(scalar)

    fuel_capacity = outputs.get("max_fuel_mass")
    initial_fuel = getattr(mass_properties, "fuel", None)
    if initial_fuel is not None:
        initial_fuel_value = np.asarray(initial_fuel, dtype=float)
        if initial_fuel_value.shape == () and np.isfinite(float(initial_fuel_value)):
            outputs["initial_fuel_mass"] = float(initial_fuel_value)
            outputs["fuel_remaining"] = float(initial_fuel_value) - outputs["fuel_burn"]
            if fuel_capacity is not None and fuel_capacity > 0.0:
                outputs["fuel_margin"] = float(
                    outputs["fuel_remaining"] / fuel_capacity
                )
    return outputs


def cruise_mission_converged(
    mission_result: Any,
    *,
    segment_tag: str = "cruise",
    residual_tolerance: float = 1.0e-5,
) -> bool:
    """Check the converged force-equilibrium residuals of the cruise segment."""
    if not np.isfinite(residual_tolerance) or residual_tolerance <= 0.0:
        raise ValueError("residual_tolerance must be finite and positive.")
    try:
        segment = mission_result.segments[segment_tag]
        force_x = _finite_array(
            segment.state.residuals.mission.force_x, "mission force_x residual"
        )
        force_z = _finite_array(
            segment.state.residuals.mission.force_z, "mission force_z residual"
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return False
    return bool(
        np.max(np.abs(force_x)) <= residual_tolerance
        and np.max(np.abs(force_z)) <= residual_tolerance
    )


__all__ = [
    "build_vehicle_analyses",
    "set_control_surface_deflection",
    "build_trim_constrained_cruise_mission",
    "extract_cruise_mission_metrics",
    "cruise_mission_converged",
]
