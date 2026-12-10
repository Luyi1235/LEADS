"""Native RCAIDE mission builders and trim/stability metric extraction.

The mission bridge builds native sequential climb/cruise/descent segments.
Throttle and pitch angle close axial/vertical force equilibrium in each
segment. Elevator deflection and payload loading stations are outer design
variables; cruise pitching moment, static margin, CG drift, weight and fuel
reserve are exposed as constraints in JointDesignProblem.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import numpy as np

from .mission_feedback import install_sequential_mission_feedback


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


def _enable_vlm_control_surface_flags(
    aerodynamics: Any,
    vehicle: Any,
    *,
    surface_lookup: Any = None,
) -> tuple[str, ...]:
    """Enable native VLM surrogate channels for the physical control surfaces.

    RCAIDE's VLM analysis defaults every control-surface flag to False. The
    surrogate evaluator skips a surface unless its matching flag is enabled,
    even when the vehicle contains that component and Mission supplies a
    nonzero deflection. Use the upstream control-surface registry so compound
    surfaces (Elevon, Flaperon and Ruddervator) activate both registered modes.
    """
    if surface_lookup is None:
        try:
            from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.control_surface_registry import (
                lookup as surface_lookup,
            )
        except ImportError as error:
            raise ImportError(
                "Enabling native VLM controls requires the pinned RCAIDE control-surface registry."
            ) from error
    if not callable(surface_lookup):
        raise TypeError("surface_lookup must be callable.")
    enabled: set[str] = set()
    for wing in vehicle.wings:
        for control_surface in wing.control_surfaces:
            for row in surface_lookup(control_surface):
                if len(row) != 5:
                    raise ValueError("Control-surface registry rows must contain five fields.")
                flag = row[3]
                if not isinstance(flag, str) or not flag.strip():
                    raise ValueError("Control-surface registry flags must be non-empty strings.")
                if not hasattr(aerodynamics, flag):
                    raise AttributeError(f"Native VLM analysis does not expose {flag!r}.")
                setattr(aerodynamics, flag, True)
                enabled.add(flag)
    return tuple(sorted(enabled))


def build_vehicle_analyses(
    vehicle: Any,
    *,
    layout: str,
    mach: float = 0.78,
    spanwise_panels: int = 12,
    chordwise_panels: int = 4,
    compute_center_of_gravity: bool = True,
    update_max_fuel_capacity: bool = True,
    compute_moments_of_inertia: bool = False,
    layout_mass_properties: Any = None,
) -> Any:
    """Create native analyses, optionally using a layout-specific OEW mass model."""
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
    if not isinstance(update_max_fuel_capacity, bool):
        raise TypeError("update_max_fuel_capacity must be boolean.")
    if not isinstance(compute_moments_of_inertia, bool):
        raise TypeError("compute_moments_of_inertia must be boolean.")

    try:
        import RCAIDE
    except ImportError as error:
        raise ImportError(
            "build_vehicle_analyses requires the pinned RCAIDE_LEADS submodule on PYTHONPATH."
        ) from error

    mass_model = None
    if layout_mass_properties is not None:
        from .mass_properties import LayoutMassProperties, install_layout_mass_properties
        if not isinstance(layout_mass_properties, LayoutMassProperties):
            raise TypeError("layout_mass_properties must be a LayoutMassProperties object.")
        install_layout_mass_properties(vehicle, layout_mass_properties)
        mass_model = layout_mass_properties

    analysis = RCAIDE.Framework.Analyses.Vehicle()
    analysis.vehicle = vehicle

    geometry = RCAIDE.Framework.Analyses.Geometry.Geometry()
    # The transition hybrid retains the 737 tank system. Recomputing tank
    # volume from its expanded screening wing would create a nonphysical fuel
    # capacity, so callers can preserve the reference tank mass limit.
    geometry.settings.update_max_fuel = (
        update_max_fuel_capacity
        and not (mass_model is not None and mass_model.max_fuel_mass_kg is not None)
    )
    analysis.append(geometry)

    if layout.lower() in ("bwb", "blended_wing_body"):
        weights = RCAIDE.Framework.Analyses.Weights.Conventional_BWB()
    else:
        weights = RCAIDE.Framework.Analyses.Weights.Conventional_Transport()
    weights.settings.FLOPS.fidelity = "Simple"
    weights.settings.run_weights_analysis = mass_model is None
    weights.settings.overwrite_operating_empty_weight = mass_model is None
    weights.settings.update_max_fuel_mass = (
        update_max_fuel_capacity
        and not (mass_model is not None and mass_model.max_fuel_mass_kg is not None)
    )
    # A supplied layout model replaces the empirical OEW buildup. RCAIDE still
    # computes CG and inertia from installed mass elements plus native dynamic
    # payload/fuel components, preserving Mission fuel-burn effects.
    weights.settings.run_center_of_gravity_analysis = (
        True if mass_model is not None else compute_center_of_gravity
    )
    weights.settings.run_moments_of_inertia_analysis = (
        True if mass_model is not None else compute_moments_of_inertia
    )
    analysis.append(weights)

    aerodynamics = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method()
    aerodynamics.settings.number_of_spanwise_panels = int(spanwise_panels)
    aerodynamics.settings.number_of_chordwise_panels = int(chordwise_panels)
    enabled_control_flags = _enable_vlm_control_surface_flags(aerodynamics, vehicle)
    aerodynamics.active_control_surface_flags = enabled_control_flags
    mach_grid = np.unique(np.asarray([0.50, 0.60, 0.70, 0.78, 0.85, mach], dtype=float))
    mach_grid = mach_grid[(mach_grid >= 0.30) & (mach_grid <= 0.95)]
    aerodynamics.training.Mach = mach_grid
    aerodynamics.training.angle_of_attack = np.deg2rad(
        np.asarray([-4.0, 0.0, 4.0, 8.0, 12.0], dtype=float)
    )
    analysis.append(aerodynamics)

    stability = RCAIDE.Framework.Analyses.Stability.Vortex_Lattice_Method()
    stability.settings.number_of_spanwise_vortices = int(spanwise_panels)
    stability.settings.number_of_chordwise_vortices = int(chordwise_panels)
    stability.training.Mach = mach_grid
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
    wings = vehicle.wings
    wing_items = wings.values() if isinstance(wings, Mapping) else wings
    for wing in wing_items:
        if wing_tag is not None and getattr(wing, "tag", None) != wing_tag:
            continue
        controls = wing.control_surfaces
        control_items = controls.values() if isinstance(controls, Mapping) else controls
        for surface in control_items:
            if getattr(surface, "tag", None) == surface_tag:
                matches.append(surface)
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one control surface {surface_tag!r}; found {len(matches)}."
        )
    matches[0].deflection = value


def configure_symmetric_elevons(
    vehicle: Any,
    *,
    wing_tag: str = "main_wing",
    surface_tags: tuple[str, ...] = ("flap", "aileron"),
    elevon_factory: Any = None,
) -> tuple[str, ...]:
    """Convert selected BWB pitch surfaces to synchronized symmetric elevons.

    RCAIDE's ordinary aileron duplicates with opposite signs. A pitch-control
    mode needs the left/right surfaces to move together, so the selected
    surfaces are copied into native Elevon components with sign_duplicate=+1.
    The conversion is performed on the candidate vehicle, never on a reference
    vehicle shared by another design evaluation.
    """
    if not isinstance(wing_tag, str) or not wing_tag.strip():
        raise ValueError("wing_tag must be a non-empty string.")
    tags = tuple(surface_tags)
    if (
        not tags
        or any(not isinstance(tag, str) or not tag.strip() for tag in tags)
        or len(set(tags)) != len(tags)
    ):
        raise ValueError("surface_tags must contain unique non-empty strings.")

    wings = vehicle.wings
    wing_items = wings.values() if isinstance(wings, Mapping) else wings
    wing_matches = [
        wing for wing in wing_items if getattr(wing, "tag", None) == wing_tag
    ]
    if len(wing_matches) != 1:
        raise ValueError(
            f"Expected exactly one wing tagged {wing_tag!r}; found {len(wing_matches)}."
        )
    wing = wing_matches[0]
    controls = wing.control_surfaces
    control_items = controls.values() if isinstance(controls, Mapping) else controls
    converted: list[str] = []

    for tag in tags:
        matches = [
            surface for surface in control_items
            if getattr(surface, "tag", None) == tag
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one control surface {tag!r} on {wing_tag!r}; "
                f"found {len(matches)}."
            )
        original = matches[0]
        if type(original).__name__.lower() == "elevon":
            original.sign_duplicate = 1.0
            original.secondary_deflection = 0.0
            converted.append(tag)
            continue

        factory = elevon_factory
        if factory is None:
            try:
                import RCAIDE
                factory = RCAIDE.Library.Components.Wings.Control_Surfaces.Elevon
            except ImportError as error:
                raise ImportError(
                    "configure_symmetric_elevons requires the pinned RCAIDE Elevon component."
                ) from error
        if not callable(factory):
            raise TypeError("elevon_factory must be callable.")
        elevon = factory()
        if isinstance(original, Mapping):
            for key, value in original.items():
                try:
                    elevon[key] = deepcopy(value)
                except (AttributeError, TypeError):
                    setattr(elevon, key, deepcopy(value))
        else:
            for key, value in vars(original).items():
                setattr(elevon, key, deepcopy(value))
        elevon.tag = tag
        elevon.sign_duplicate = 1.0
        elevon.secondary_deflection = 0.0

        if isinstance(controls, Mapping):
            controls[tag] = elevon
        else:
            index = next(
                i for i, surface in enumerate(controls)
                if getattr(surface, "tag", None) == tag
            )
            controls[index] = elevon
        control_items = controls.values() if isinstance(controls, Mapping) else controls
        converted.append(tag)

    return tuple(converted)


def set_control_surface_deflections(
    vehicle: Any,
    commands: Mapping[str, float],
    *,
    wing_tag: str | None = None,
) -> None:
    """Apply a named set of physical control-surface commands in radians."""
    if not isinstance(commands, Mapping) or not commands:
        raise ValueError("commands must be a non-empty mapping of surface tags to radians.")
    for tag, value in commands.items():
        if not isinstance(tag, str) or not tag.strip():
            raise ValueError("Every control-surface command must have a non-empty tag.")
        set_control_surface_deflection(
            vehicle,
            surface_tag=tag,
            deflection_radians=value,
            wing_tag=wing_tag,
        )



def apply_scheduled_control_allocation(
    vehicle: Any,
    schedule: Any,
    state: Any,
    target_residual: Any,
    *,
    wing_tag: str | None = None,
    **allocation_options: Any,
) -> Any:
    """Apply one state-scheduled allocation to a fresh RCAIDE vehicle.

    This is the vehicle-side bridge used before constructing/evaluating a
    segment. A later Mission integration can call the same operation from a
    segment-specific configuration/update hook so each mission segment uses
    its own scheduled command.
    """
    from .control_allocation import (
        ControlEffectivenessSchedule,
        allocate_scheduled_controls,
    )

    if not isinstance(schedule, ControlEffectivenessSchedule):
        raise TypeError("schedule must be a ControlEffectivenessSchedule.")
    result = allocate_scheduled_controls(
        schedule, state, target_residual, **allocation_options
    )
    if not result.allocation.success:
        raise RuntimeError("Scheduled control allocation did not converge.")
    commands = dict(zip(schedule.control_names, result.allocation.commands))
    set_control_surface_deflections(vehicle, commands, wing_tag=wing_tag)
    return result


def shift_payload_loading_stations(
    vehicle: Any,
    shift_m: float,
    *,
    layout_rebuilder: Any = None,
) -> tuple[str, ...]:
    """Shift cabin/cargo payload stations and rebuild RCAIDE passenger layouts.

    This is a loading-schedule variable, not a structural translation of the
    fuselage or wing. RCAIDE then recomputes aircraft CG from component masses,
    passenger seating layouts, cargo-bay locations and fuel tanks.
    """
    value = float(shift_m)
    if not np.isfinite(value):
        raise ValueError("shift_m must be finite.")
    if layout_rebuilder is None:
        try:
            from RCAIDE.Library.Methods.Geometry.LOPA.compute_layout_of_passenger_accommodations import (
                compute_layout_of_passenger_accommodations,
            )
        except ImportError as error:
            raise ImportError(
                "shift_payload_loading_stations requires RCAIDE or an explicit layout_rebuilder."
            ) from error
        layout_rebuilder = compute_layout_of_passenger_accommodations
    if not callable(layout_rebuilder):
        raise TypeError("layout_rebuilder must be callable.")

    shifted: list[str] = []
    seen_cabins: set[int] = set()
    for collection_name in ("fuselages", "wings"):
        for parent in getattr(vehicle, collection_name, ()):
            cabins = getattr(parent, "cabins", ())
            if not cabins:
                continue
            for cabin in cabins:
                if id(cabin) in seen_cabins:
                    continue
                seen_cabins.add(id(cabin))
                origin = _finite_array(cabin.origin, f"{cabin.tag} cabin origin")
                if origin.size != 3:
                    raise ValueError(f"{cabin.tag} cabin origin must contain one 3D point.")
                origin = origin.reshape(1, 3).copy()
                origin[0, 0] += value
                cabin.origin = origin.tolist()
                shifted.append(f"{getattr(parent, 'tag', collection_name)}.{cabin.tag}")
            layout_rebuilder(parent)

    for cargo_bay in getattr(vehicle, "cargo_bays", ()):
        origin = _finite_array(cargo_bay.origin, f"{cargo_bay.tag} cargo-bay origin")
        if origin.size != 3:
            raise ValueError(f"{cargo_bay.tag} cargo-bay origin must contain one 3D point.")
        origin = origin.reshape(1, 3).copy()
        origin[0, 0] += value
        cargo_bay.origin = origin.tolist()
        shifted.append(f"cargo_bays.{cargo_bay.tag}")

    if not shifted:
        raise ValueError("vehicle contains no cabin or cargo-bay payload stations to shift.")
    return tuple(shifted)

def build_trim_constrained_cruise_mission(
    vehicle: Any,
    analyses: Any,
    *,
    altitude: float,
    air_speed: float,
    distance: float,
    solver_tolerance: float = 1.0e-6,
    number_of_control_points: int = 5,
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
    base_segment.state.numerics.mission_solver.type = "optimize"
    base_segment.state.numerics.mission_solver.tolerance = float(solver_tolerance)
    base_segment.state.numerics.mission_solver.max_evaluations = 300
    base_segment.state.numerics.mission_solver.print_output = False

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




def _apply_segment_control_configuration(
    segment: Any,
    vehicle: Any,
    commands: Mapping[str, float],
    *,
    config_factory: Any = None,
) -> None:
    """Attach a per-segment RCAIDE vehicle configuration with control commands."""
    if not commands:
        return
    if config_factory is None:
        try:
            import RCAIDE
            config_factory = RCAIDE.Library.Components.Configs.Config
        except ImportError as error:
            raise ImportError(
                "Per-segment control scheduling requires RCAIDE vehicle Configs."
            ) from error
    if not callable(config_factory):
        raise TypeError("config_factory must be callable.")
    configuration = config_factory(vehicle)
    configuration.tag = f"{getattr(vehicle, 'tag', 'vehicle')}_{segment.tag}_controls"
    for surface_tag, deflection in commands.items():
        set_control_surface_deflection(
            configuration,
            surface_tag=surface_tag,
            deflection_radians=deflection,
        )
    # Config(vehicle) snapshots an initially empty diff. Refresh it after
    # changing surface deflections; unlike Config_Container.append(), direct
    # assignment to segment.analyses.vehicle does not refresh the diff.
    store_diff = getattr(configuration, "store_diff", None)
    if callable(store_diff):
        store_diff()
    # The upstream mission configurations pre-process converts this Diffed_Data
    # configuration back to the shared base vehicle and applies its own values
    # immediately before each segment is initialized and solved.
    segment.analyses.vehicle = configuration


def _configure_force_trim_segment(
    segment: Any,
    analyses: Any,
    vehicle: Any,
    *,
    throttle_guess: float = 0.5,
    pitch_guess_degrees: float = 3.0,
    pitch_moment_trim: bool = False,
    elevator_trim_guess_degrees: float = 0.0,
    elevator_trim_bounds_degrees: tuple[float, float] = (-25.0, 25.0),
) -> None:
    """Configure bounded force trim and optional inner Mission pitch-moment trim."""
    if not isinstance(pitch_moment_trim, bool):
        raise TypeError("pitch_moment_trim must be boolean.")
    bounds = np.asarray(elevator_trim_bounds_degrees, dtype=float)
    guess = float(elevator_trim_guess_degrees)
    if bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or bounds[0] >= bounds[1]:
        raise ValueError("elevator_trim_bounds_degrees must be a finite increasing pair.")
    if not np.isfinite(guess) or not bounds[0] <= guess <= bounds[1]:
        raise ValueError("elevator_trim_guess_degrees must lie inside the elevator bounds.")
    segment.analyses.extend(analyses)
    segment.flight_dynamics.force_x = True
    segment.flight_dynamics.force_z = True
    segment.flight_dynamics.moment_y = pitch_moment_trim
    segment.assigned_control_variables.throttle.active = True
    segment.assigned_control_variables.throttle.assigned_propulsors = [
        _propulsor_tags(vehicle)
    ]
    segment.assigned_control_variables.throttle.initial_guess_values = [
        [float(throttle_guess)]
    ]
    segment.assigned_control_variables.throttle.bounds = [[0.0, 1.0]]
    segment.assigned_control_variables.pitch_angle.active = True
    segment.assigned_control_variables.pitch_angle.initial_guess_values = [
        [float(np.deg2rad(pitch_guess_degrees))]
    ]
    segment.assigned_control_variables.pitch_angle.bounds = [[
        float(np.deg2rad(-10.0)), float(np.deg2rad(20.0))
    ]]
    segment.assigned_control_variables.elevator_deflection.active = pitch_moment_trim
    if pitch_moment_trim:
        segment.assigned_control_variables.elevator_deflection.initial_guess_values = [
            [float(np.deg2rad(guess))]
        ]
        segment.assigned_control_variables.elevator_deflection.bounds = [[
            float(np.deg2rad(bounds[0])), float(np.deg2rad(bounds[1]))
        ]]


def build_standard_climb_cruise_descent_mission(
    vehicle: Any,
    analyses: Any,
    *,
    altitude: float,
    air_speed: float,
    cruise_distance: float,
    climb_rate: float = 6.0,
    descent_rate: float = 5.0,
    climb_speed_fraction: float = 0.90,
    descent_speed_fraction: float = 0.90,
    solver_tolerance: float = 1.0e-6,
    number_of_control_points: int = 5,
    mission_tag: str = "climb_cruise_descent",
    pitch_moment_trim: bool = False,
    elevator_trim_guess_degrees: float = 0.0,
    elevator_trim_bounds_degrees: tuple[float, float] = (-25.0, 25.0),
    control_commands_by_segment: Mapping[str, Mapping[str, float]] | None = None,
    warm_start_from_previous_segment: bool = True,
) -> Any:
    """Build a native sequential climb/cruise/descent mission.

    All segments solve axial/vertical force equilibrium. When
    pitch_moment_trim is enabled, RCAIDE also solves moment_y=0 with a
    bounded elevator unknown in each segment. This is an inner Mission
    trim equation, not a post-processing coefficient constraint. The profile
    excludes ground takeoff/landing, approach, alternate and reserve segments.
    control_commands_by_segment applies independently scheduled surface
    deflections through RCAIDE vehicle Configs before each segment is solved.
    warm_start_from_previous_segment transfers converged solver unknowns to
    the next segment as bounded initial guesses; it does not impose hard
    control continuity or actuator-rate constraints.
    """
    values = np.asarray(
        [
            altitude, air_speed, cruise_distance, climb_rate, descent_rate,
            climb_speed_fraction, descent_speed_fraction, solver_tolerance,
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(values)):
        raise ValueError("Mission profile values must be finite.")
    if np.any(values[:5] <= 0.0) or solver_tolerance <= 0.0:
        raise ValueError("Altitude, speed, distance, rates and tolerance must be positive.")
    if not 0.0 < climb_speed_fraction <= 1.0:
        raise ValueError("climb_speed_fraction must lie in (0, 1].")
    if not 0.0 < descent_speed_fraction <= 1.0:
        raise ValueError("descent_speed_fraction must lie in (0, 1].")
    if isinstance(number_of_control_points, bool) or int(number_of_control_points) != number_of_control_points or number_of_control_points < 2:
        raise ValueError("number_of_control_points must be an integer >= 2.")
    if not isinstance(mission_tag, str) or not mission_tag:
        raise ValueError("mission_tag must be a non-empty string.")
    if not isinstance(pitch_moment_trim, bool):
        raise TypeError("pitch_moment_trim must be boolean.")
    if not isinstance(warm_start_from_previous_segment, bool):
        raise TypeError("warm_start_from_previous_segment must be boolean.")
    trim_bounds = np.asarray(elevator_trim_bounds_degrees, dtype=float)
    trim_guess = float(elevator_trim_guess_degrees)
    if trim_bounds.shape != (2,) or not np.all(np.isfinite(trim_bounds)) or trim_bounds[0] >= trim_bounds[1]:
        raise ValueError("elevator_trim_bounds_degrees must be a finite increasing pair.")
    if not np.isfinite(trim_guess) or not trim_bounds[0] <= trim_guess <= trim_bounds[1]:
        raise ValueError("elevator_trim_guess_degrees must lie inside the elevator bounds.")
    if control_commands_by_segment is None:
        segment_commands = {}
    elif not isinstance(control_commands_by_segment, Mapping):
        raise TypeError("control_commands_by_segment must be a mapping of segment tags to control commands.")
    else:
        segment_commands = {}
        allowed_segments = {"climb", "cruise", "descent"}
        for segment_tag, commands in control_commands_by_segment.items():
            if segment_tag not in allowed_segments:
                raise ValueError(f"Unknown mission segment in control schedule: {segment_tag!r}.")
            if not isinstance(commands, Mapping):
                raise TypeError(f"Control commands for {segment_tag!r} must be a mapping.")
            cleaned = {}
            for surface_tag, deflection in commands.items():
                if not isinstance(surface_tag, str) or not surface_tag.strip():
                    raise ValueError("Scheduled control-surface tags must be non-empty strings.")
                value = float(deflection)
                if not np.isfinite(value):
                    raise ValueError(f"Scheduled deflection for {surface_tag!r} must be finite.")
                cleaned[surface_tag] = value
            segment_commands[segment_tag] = cleaned

    try:
        import RCAIDE
    except ImportError as error:
        raise ImportError(
            "build_standard_climb_cruise_descent_mission requires the pinned RCAIDE_LEADS submodule."
        ) from error

    mission = RCAIDE.Framework.Mission.Sequential_Segments()
    mission.tag = mission_tag
    segments = RCAIDE.Framework.Mission.Segments
    base = segments.Segment()
    base.state.numerics.number_of_control_points = int(number_of_control_points)
    # Use the same bounded RCAIDE SLSQP solver for force-only and full
    # force-plus-moment trim. Pitch-moment trim adds the matching elevator
    # unknown and moment_y residual, preserving a square control problem.
    base.state.numerics.mission_solver.type = "optimize"
    base.state.numerics.mission_solver.tolerance = float(solver_tolerance)
    base.state.numerics.mission_solver.max_evaluations = 300
    base.state.numerics.mission_solver.print_output = False

    climb = segments.Climb.Constant_Speed_Constant_Rate(base)
    climb.tag = "climb"
    climb.altitude_start = 0.0
    climb.altitude_end = float(altitude)
    climb.air_speed = float(air_speed) * float(climb_speed_fraction)
    climb.climb_rate = float(climb_rate)
    climb_commands = segment_commands.get("climb", {})
    climb_trim_guess = (
        float(np.rad2deg(climb_commands["elevator"]))
        if pitch_moment_trim and "elevator" in climb_commands else trim_guess
    )
    _configure_force_trim_segment(
        climb, analyses, vehicle, throttle_guess=0.75, pitch_guess_degrees=5.0,
        pitch_moment_trim=pitch_moment_trim,
        elevator_trim_guess_degrees=climb_trim_guess,
        elevator_trim_bounds_degrees=tuple(trim_bounds),
    )
    _apply_segment_control_configuration(
        climb, vehicle, climb_commands,
        config_factory=RCAIDE.Library.Components.Configs.Config,
    )
    mission.append_segment(climb)

    cruise = segments.Cruise.Constant_Speed_Constant_Altitude(base)
    cruise.tag = "cruise"
    cruise.altitude = float(altitude)
    cruise.air_speed = float(air_speed)
    cruise.distance = float(cruise_distance)
    cruise_commands = segment_commands.get("cruise", {})
    cruise_trim_guess = (
        float(np.rad2deg(cruise_commands["elevator"]))
        if pitch_moment_trim and "elevator" in cruise_commands else trim_guess
    )
    _configure_force_trim_segment(
        cruise, analyses, vehicle, throttle_guess=0.5, pitch_guess_degrees=3.0,
        pitch_moment_trim=pitch_moment_trim,
        elevator_trim_guess_degrees=cruise_trim_guess,
        elevator_trim_bounds_degrees=tuple(trim_bounds),
    )
    _apply_segment_control_configuration(
        cruise, vehicle, cruise_commands,
        config_factory=RCAIDE.Library.Components.Configs.Config,
    )
    mission.append_segment(cruise)

    descent = segments.Descent.Constant_Speed_Constant_Rate(base)
    descent.tag = "descent"
    descent.altitude_start = float(altitude)
    descent.altitude_end = 0.0
    descent.air_speed = float(air_speed) * float(descent_speed_fraction)
    descent.descent_rate = float(descent_rate)
    descent_commands = segment_commands.get("descent", {})
    descent_trim_guess = (
        float(np.rad2deg(descent_commands["elevator"]))
        if pitch_moment_trim and "elevator" in descent_commands else trim_guess
    )
    _configure_force_trim_segment(
        descent, analyses, vehicle, throttle_guess=0.25, pitch_guess_degrees=0.0,
        pitch_moment_trim=pitch_moment_trim,
        elevator_trim_guess_degrees=descent_trim_guess,
        elevator_trim_bounds_degrees=tuple(trim_bounds),
    )
    _apply_segment_control_configuration(
        descent, vehicle, descent_commands,
        config_factory=RCAIDE.Library.Components.Configs.Config,
    )
    mission.append_segment(descent)
    if warm_start_from_previous_segment:
        install_sequential_mission_feedback(mission)
    return mission


def extract_sequential_mission_metrics(
    mission_result: Any,
    vehicle: Any,
    design: Any = None,
    *,
    segment_tags: tuple[str, ...] = ("climb", "cruise", "descent"),
    control_surface_tags: tuple[str, ...] = ("elevator",),
    control_condition_names: Mapping[str, str] | None = None,
    expected_control_commands: Mapping[str, float] | None = None,
    expected_control_commands_by_segment: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, float]:
    """Aggregate mission-wide fuel, mass, CG, stability and selected controls."""
    del design
    if not isinstance(segment_tags, tuple) or not segment_tags:
        raise ValueError("segment_tags must be a non-empty tuple.")
    if (
        not isinstance(control_surface_tags, tuple)
        or not control_surface_tags
        or any(not isinstance(tag, str) or not tag.strip() for tag in control_surface_tags)
        or len(set(control_surface_tags)) != len(control_surface_tags)
    ):
        raise ValueError("control_surface_tags must be a non-empty tuple of unique tags.")
    # Native RCAIDE conditions are indexed by component TYPE, not physical
    # tag. For example, an aileron converted to Elevon writes to "elevon".
    aliases = dict(control_condition_names or {})
    if set(aliases) - set(control_surface_tags):
        raise ValueError("Control condition aliases must refer to selected physical tags.")
    channels = {tag: aliases.get(tag, tag) for tag in control_surface_tags}
    if any(not isinstance(name, str) or not name.strip() for name in channels.values()):
        raise ValueError("Control condition names must be non-empty strings.")
    if len(set(channels.values())) != len(channels):
        raise ValueError("Physical control surfaces must use distinct native condition channels.")
    expected = dict(expected_control_commands or {})
    if set(expected) - set(control_surface_tags):
        raise ValueError("Expected control commands must refer to selected physical tags.")
    if any(not np.isfinite(float(value)) for value in expected.values()):
        raise ValueError("Expected control commands must be finite.")
    expected_by_segment = dict(expected_control_commands_by_segment or {})
    if set(expected_by_segment) - set(segment_tags):
        raise ValueError("Per-segment expected commands reference an unselected mission segment.")
    for segment_tag, commands in expected_by_segment.items():
        if not isinstance(commands, Mapping) or set(commands) - set(control_surface_tags):
            raise ValueError(f"Expected commands for {segment_tag!r} must use selected control-surface tags.")
        if any(not np.isfinite(float(value)) for value in commands.values()):
            raise ValueError(f"Expected commands for {segment_tag!r} must be finite.")
    segments = [mission_result.segments[tag] for tag in segment_tags]
    if "cruise" not in segment_tags:
        raise ValueError("segment_tags must include the cruise segment.")
    cruise = mission_result.segments["cruise"]
    first_conditions = segments[0].conditions
    last_conditions = segments[-1].conditions

    initial_mass = _finite_array(
        first_conditions.weights.vehicle.mass, "initial mission mass"
    ).reshape(-1)
    final_mass = _finite_array(
        last_conditions.weights.vehicle.mass, "final mission mass"
    ).reshape(-1)
    if initial_mass.size < 1 or final_mass.size < 1:
        raise ValueError("Mission mass histories must not be empty.")

    cg_histories = [
        _finite_array(
            segment.conditions.weights.vehicle.global_center_of_gravity,
            f"{tag} CG",
        ).reshape((-1, 3))
        for tag, segment in zip(segment_tags, segments)
    ]
    static_margin_histories = [
        _finite_array(
            segment.conditions.static_stability.static_margin,
            f"{tag} static margin",
        ).reshape(-1)
        for tag, segment in zip(segment_tags, segments)
    ]
    neutral_point_cruise = _finite_array(
        cruise.conditions.static_stability.neutral_point,
        "cruise neutral point",
    ).reshape(-1)
    cm_cruise = _finite_array(
        cruise.conditions.static_stability.coefficients.M,
        "cruise pitching-moment coefficient",
    ).reshape(-1)
    cm_all = [
        _finite_array(
            segment.conditions.static_stability.coefficients.M,
            f"{tag} pitching-moment coefficient",
        ).reshape(-1)
        for tag, segment in zip(segment_tags, segments)
    ]
    control_surface_histories: dict[str, list[np.ndarray]] = {}
    for surface_tag in control_surface_tags:
        histories = []
        for segment_tag, segment in zip(segment_tags, segments):
            surface = getattr(
                segment.conditions.control_surfaces, channels[surface_tag], None
            )
            if surface is None or not hasattr(surface, "deflection"):
                raise ValueError(
                    f"{segment_tag} mission output is missing control surface "
                    f"{surface_tag!r}."
                )
            history = _finite_array(
                surface.deflection,
                f"{segment_tag} {surface_tag} deflection",
            ).reshape(-1)
            if history.size != cm_all[segment_tags.index(segment_tag)].size:
                raise ValueError(f"{segment_tag} {surface_tag} control history size mismatch.")
            if surface_tag in expected and not np.allclose(
                history, float(expected[surface_tag]), rtol=0.0, atol=1.0e-8
            ):
                raise ValueError(
                    f"{segment_tag} {surface_tag} command mismatch on native "
                    f"channel {channels[surface_tag]!r}."
                )
            segment_expected = expected_by_segment.get(segment_tag, {})
            if surface_tag in segment_expected and not np.allclose(
                history, float(segment_expected[surface_tag]), rtol=0.0, atol=1.0e-8
            ):
                raise ValueError(
                    f"{segment_tag} {surface_tag} command mismatch against its "
                    "segment-specific RCAIDE configuration."
                )
            histories.append(history)
        control_surface_histories[surface_tag] = histories
    force_x_histories = [
        _finite_array(
            segment.state.residuals.mission.force_x,
            f"{tag} axial force residual",
        ).reshape(-1)
        for tag, segment in zip(segment_tags, segments)
    ]
    force_z_histories = [
        _finite_array(
            segment.state.residuals.mission.force_z,
            f"{tag} vertical force residual",
        ).reshape(-1)
        for tag, segment in zip(segment_tags, segments)
    ]
    range_history = _finite_array(
        last_conditions.frames.inertial.aircraft_range,
        "final mission aircraft range",
    ).reshape(-1)

    cg_all = np.concatenate(cg_histories, axis=0)
    cm_all_values = np.concatenate(cm_all)
    force_all = np.concatenate(
        [np.abs(item) for item in force_x_histories + force_z_histories]
    )
    outputs = {
        "fuel_burn": float(initial_mass[0] - final_mass[-1]),
        "takeoff_mass": float(initial_mass[0]),
        "landing_mass": float(final_mass[-1]),
        "cg_x_initial": float(cg_histories[0][0, 0]),
        "cg_x_final": float(cg_histories[-1][-1, 0]),
        "cg_x_mean": float(np.mean(cg_all[:, 0])),
        "cg_x_drift": float(cg_histories[-1][-1, 0] - cg_histories[0][0, 0]),
        "cg_x_drift_abs": float(abs(cg_histories[-1][-1, 0] - cg_histories[0][0, 0])),
        "neutral_point_x": float(np.mean(neutral_point_cruise)),
        "static_margin_min": float(
            min(np.min(history) for history in static_margin_histories)
        ),
        "pitch_moment_coefficient": float(np.mean(cm_cruise)),
        "pitch_moment_coefficient_abs_max": float(np.max(np.abs(cm_cruise))),
        "pitch_moment_coefficient_mission_abs_max": float(np.max(np.abs(cm_all_values))),
        "lift_trim_residual": float(np.mean(force_z_histories[segment_tags.index("cruise")])),
        "axial_force_residual": float(np.mean(force_x_histories[segment_tags.index("cruise")])),
        "mission_force_residual_max": float(np.max(force_all)),
        "range": float(range_history[-1]),
    }
    for tag, history in zip(segment_tags, cm_all):
        outputs[f"{tag}_pitch_moment_coefficient_abs_max"] = float(
            np.max(np.abs(history))
        )
    pitch_moment_residuals = {}
    for tag, segment in zip(segment_tags, segments):
        mission_residuals = getattr(segment.state.residuals, "mission", None)
        moment_y = getattr(mission_residuals, "moment_y", None)
        if moment_y is not None:
            history = _finite_array(moment_y, f"{tag} pitch-moment residual").reshape(-1)
            if history.size != cm_all[segment_tags.index(tag)].size:
                raise ValueError(f"{tag} pitch-moment residual history size mismatch.")
            pitch_moment_residuals[tag] = history
            outputs[f"{tag}_pitch_moment_residual_max"] = float(np.max(np.abs(history)))
    if pitch_moment_residuals:
        outputs["mission_pitch_moment_residual_max"] = float(
            max(np.max(np.abs(history)) for history in pitch_moment_residuals.values())
        )
    all_control_deflections = []
    for surface_tag, histories in control_surface_histories.items():
        all_values = np.concatenate(histories)
        cruise_values = histories[segment_tags.index("cruise")]
        outputs[f"{surface_tag}_deflection_rad"] = float(np.mean(cruise_values))
        outputs[f"{surface_tag}_deflection_max"] = float(np.max(np.abs(all_values)))
        for segment_tag, history in zip(segment_tags, histories):
            outputs[f"{segment_tag}_{surface_tag}_deflection_rad"] = float(np.mean(history))
            outputs[f"{segment_tag}_{surface_tag}_deflection_max"] = float(np.max(np.abs(history)))
        all_control_deflections.append(all_values)
    all_control_values = np.concatenate(all_control_deflections)
    outputs["pitch_control_deflection_max"] = float(
        np.max(np.abs(all_control_values))
    )
    outputs["pitch_control_deflection_rms"] = float(
        np.sqrt(np.mean(np.square(all_control_values)))
    )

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

    if "max_takeoff_mass" in outputs:
        outputs["mtow_margin"] = outputs["max_takeoff_mass"] - outputs["takeoff_mass"]
    if "max_payload_mass" in outputs and "payload_mass" in outputs:
        outputs["payload_margin"] = outputs["max_payload_mass"] - outputs["payload_mass"]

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


def sequential_mission_converged(
    mission_result: Any,
    *,
    segment_tags: tuple[str, ...] = ("climb", "cruise", "descent"),
    residual_tolerance: float = 1.0e-5,
    require_pitch_moment_trim: bool = False,
    moment_residual_tolerance: float = 1.0e-5,
) -> bool:
    """Require force equilibrium and optionally pitch-moment closure in every segment."""
    if not isinstance(require_pitch_moment_trim, bool):
        raise TypeError("require_pitch_moment_trim must be boolean.")
    if not np.isfinite(moment_residual_tolerance) or moment_residual_tolerance <= 0.0:
        raise ValueError("moment_residual_tolerance must be finite and positive.")
    return bool(
        segment_tags
        and all(
            cruise_mission_converged(
                mission_result,
                segment_tag=tag,
                residual_tolerance=residual_tolerance,
                require_pitch_moment_trim=require_pitch_moment_trim,
                moment_residual_tolerance=moment_residual_tolerance,
            )
            for tag in segment_tags
        )
    )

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
    require_pitch_moment_trim: bool = False,
    moment_residual_tolerance: float = 1.0e-5,
) -> bool:
    """Check force balance and optionally pitch-moment closure for one segment."""
    if not np.isfinite(residual_tolerance) or residual_tolerance <= 0.0:
        raise ValueError("residual_tolerance must be finite and positive.")
    if not isinstance(require_pitch_moment_trim, bool):
        raise TypeError("require_pitch_moment_trim must be boolean.")
    if not np.isfinite(moment_residual_tolerance) or moment_residual_tolerance <= 0.0:
        raise ValueError("moment_residual_tolerance must be finite and positive.")
    try:
        segment = mission_result.segments[segment_tag]
        force_x = _finite_array(
            segment.state.residuals.mission.force_x, "mission force_x residual"
        )
        force_z = _finite_array(
            segment.state.residuals.mission.force_z, "mission force_z residual"
        )
        if np.max(np.abs(force_x)) > residual_tolerance or np.max(np.abs(force_z)) > residual_tolerance:
            return False
        if require_pitch_moment_trim:
            moment_y = _finite_array(
                segment.state.residuals.mission.moment_y,
                "mission moment_y residual",
            )
            return bool(np.max(np.abs(moment_y)) <= moment_residual_tolerance)
        return True
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


__all__ = [
    "build_vehicle_analyses",
    "set_control_surface_deflection",
    "configure_symmetric_elevons",
    "set_control_surface_deflections",
    "shift_payload_loading_stations",
    "build_trim_constrained_cruise_mission",
    "build_standard_climb_cruise_descent_mission",
    "extract_cruise_mission_metrics",
    "extract_sequential_mission_metrics",
    "cruise_mission_converged",
    "sequential_mission_converged",
    "install_sequential_mission_feedback",
]
