"""Concept aircraft inputs and native Mission for the twin-engine layout path."""

from copy import deepcopy

import numpy as np

from .hwb_layout_analysis import build_screening_vehicle
from .hwb_layout_path import blend, ease


def _evaluate_commanded_lattice(state, settings, vehicle):
    """Feed each native Mission pitch command into its direct VLM lattice."""
    from RCAIDE.Framework.Core import Data
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method import VLM

    conditions = state.conditions
    surfaces = [(surface, surface.deflection) for wing in vehicle.wings
                for surface in wing.control_surfaces if surface.tag in {"elevator", "elevon"}]
    angles = conditions.aerodynamics.angles
    stream = conditions.freestream
    stability = conditions.static_stability
    cases = []
    try:
        for index in range(len(angles.alpha)):
            row = slice(index, index + 1)
            for surface, _ in surfaces:
                surface.deflection = float(conditions.control_surfaces[surface.tag].deflection[row].item())
            point = Data(
                aerodynamics=Data(angles=Data(alpha=angles.alpha[row], beta=angles.beta[row])),
                freestream=Data(velocity=stream.velocity[row], mach_number=stream.mach_number[row]),
                static_stability=Data(pitch_rate=stability.pitch_rate[row],
                                      roll_rate=stability.roll_rate[row], yaw_rate=stability.yaw_rate[row]),
                energy=conditions.energy,
            )
            cases.append(VLM(point, settings, vehicle))
    finally:
        for surface, deflection in surfaces:
            surface.deflection = deflection

    def rows(field):
        return np.concatenate([case[field] for case in cases], axis=0)

    def wing_rows(field):
        return Data({tag: np.concatenate([case[field][tag] for case in cases], axis=0)
                     for tag in vehicle.wings.keys()})

    aerodynamics = conditions.aerodynamics
    lift = aerodynamics.coefficients.lift
    drag = aerodynamics.coefficients.drag
    lift.inviscid.total = rows("CLift")
    lift.inviscid.wings = wing_rows("CLift_wings")
    lift.spanwise = rows("sectional_CLift")
    drag.induced.inviscid = rows("CDrag_induced")
    drag.induced.wings = wing_rows("CDrag_induced_wings")
    drag.induced.spanwise = rows("sectional_CDrag_induced")
    aerodynamics.angles.induced = rows("alpha_induced")
    aerodynamics.coefficients.differential_surface_pressure = rows("CP")
    aerodynamics.spanwise_stations = rows("spanwise_stations")
    aerodynamics.gamma = rows("gamma")
    for axis in "XYZLMN":
        stability.coefficients[axis] = rows(f"C{axis}")


def _install_commanded_lattice(mission):
    """Replace the Mission's inviscid step after RCAIDE initializes its analyses."""
    for segment in mission.segments:
        compute = segment.analyses.aerodynamics.process.compute
        compute.lift.inviscid_wings = _evaluate_commanded_lattice
        # Dynamic modes use perturbation derivatives and do not feed the steady
        # residuals. The separate native neutral point analysis stays active.
        compute.pop("longitudinal_derivatives", None)
        compute.pop("lateral_derivatives", None)
        segment.process.post_process.pop("dynamic_stability", None)


def build_layout_mission(anchors, tracks, fraction, airfoil_directory, *, altitude=3000.0,
                         speed=150.0, cruise_distance=100_000.0, climb_rate=3.0,
                         descent_rate=5.0, payload_kg=10_000.0, fuel_kg=8_000.0,
                         spanwise=24, chordwise=12):
    """Build a native three-segment Mission from one fixed slider position."""
    import RCAIDE
    from RCAIDE.Library.Methods.Geometry.Planform import compute_fuel_volume
    from cross_layout_morphing.mass_properties import (
        LayoutMassProperties, MassElement,
    )
    from cross_layout_morphing.rcaide_mission import (
        build_standard_climb_cruise_descent_mission, build_vehicle_analyses,
    )

    vehicle = build_screening_vehicle(anchors, tracks, fraction, airfoil_directory)
    if not np.all(np.isfinite((payload_kg, fuel_kg))) or payload_kg < 0 or fuel_kg <= 0:
        raise ValueError("Provide a nonnegative payload and a positive initial fuel mass.")
    if len(anchors[2].networks.fuel.propulsors) != 2:
        raise ValueError("Mission uses the twin-engine layout path.")
    leg = int(fraction >= 0.5)
    local = ease(2 * fraction - leg)

    # A fixed reference engine cycle gives the full path comparable propulsion.
    # Place the engines at the stations that the layout generator assigned.
    stations = sorted(vehicle.networks.fuel.propulsors, key=lambda p: p.origin[0][1])
    vehicle.networks = deepcopy(anchors[0].networks)
    network = vehicle.networks.fuel
    for engine, station in zip(
        sorted(network.propulsors, key=lambda p: p.origin[0][1]), stations, strict=True,
    ):
        engine.origin = deepcopy(station.origin)
        engine.nacelle = deepcopy(station.nacelle)
        engine.nacelle.orientation_euler_angles = [0.0, 0.0, 0.0]

    # Size a conceptual wet wing box from the rebuilt airfoil sections. Its
    # common spar fractions are assumptions for Mission integration.
    wing = vehicle.wings.main_wing
    if isinstance(wing, RCAIDE.Library.Components.Wings.Blended_Wing_Body):
        # The registered sections describe a lifting surface. BWB cabin
        # sections are unavailable, and empty mass is supplied separately.
        lifting_wing = RCAIDE.Library.Components.Wings.Main_Wing()
        for key in lifting_wing.keys() & wing.keys():
            lifting_wing[key] = wing[key]
        wing = vehicle.wings.main_wing = lifting_wing
    sections = list(wing.segments)
    end = min(range(1, len(sections)), key=lambda index: abs(sections[index].percent_span_location - 0.62))
    tank = RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Integral_Tank(wing)
    tank.fuel = deepcopy(next(iter(network.sources)).fuel)
    tank.assigned_distributors = [[next(iter(network.distributors)).tag]]
    tank.segments_bounding_tank = [sections[0].tag, sections[end].tag]
    tank.segments_percent_chord_start = [0.15] * (end + 1)
    tank.segments_percent_chord_end = [0.65] * (end + 1)
    network.sources.clear()
    network.sources.append(tank)
    compute_fuel_volume(vehicle, update_max_fuel=True)
    wing_box_volume = float(tank.volume_properties.net_volume)
    # The geometric box includes space reserved for structure and cabin. Limit
    # the usable fuel installation to the common donor's concept capacity.
    fuel_capacity = min(float(vehicle.mass_properties.max_fuel), anchors[0].mass_properties.max_fuel)
    if not np.isfinite(fuel_capacity) or fuel_capacity <= 0:
        raise ValueError("The rebuilt wing did not yield a positive tank capacity.")
    if fuel_kg > fuel_capacity:
        raise ValueError(f"Requested fuel {fuel_kg:g} kg exceeds estimated tank capacity {fuel_capacity:.0f} kg.")
    tank.volume_properties.net_volume = fuel_capacity / tank.fuel.density
    vehicle.volume_properties.max_fuel = tank.volume_properties.net_volume
    tank.fuel.mass_properties.mass = float(fuel_kg)
    vehicle.mass_properties.payload = float(payload_kg)
    vehicle.mass_properties.fuel = float(fuel_kg)

    # Concept OEW schedule in kg. Bracket the HWB estimate with the earlier
    # native 737 and BWB OEW inventories. Keep the existing nominal CG schedule.
    oew_anchors = (37_264.55, 43_000.0, 48_259.16)
    oew = blend(*oew_anchors[leg:leg + 2], local)
    dry_cg = np.asarray(vehicle.mass_properties.center_of_gravity, dtype=float).reshape(3)
    length, width, height = max(wing.total_length, 0.65 * wing.spans.projected), 0.58 * wing.spans.projected, 4.0
    inertia = oew / 12 * np.diag([width**2 + height**2, length**2 + height**2, length**2 + width**2])
    cargo = RCAIDE.Library.Components.Cargo_Bays.Cargo_Bay()
    cargo.tag = "layout_payload"
    cargo.length, cargo.width, cargo.height = 4.0, 2.0, 1.5
    cargo.origin = [(dry_cg - [cargo.length / 2, 0.0, 0.0]).tolist()]
    cargo.mass_properties.mass = float(payload_kg)
    vehicle.append_component(cargo)
    model = LayoutMassProperties(
        elements=(MassElement("concept_empty_aircraft", oew, dry_cg, inertia),),
        replace_component_paths=tuple(f"wings.{wing.tag}" for wing in vehicle.wings),
        preserve_component_paths=(f"cargo_bays.{cargo.tag}", f"networks.fuel.sources.{tank.tag}.fuel"),
        max_takeoff_mass_kg=blend(*(a.mass_properties.max_takeoff for a in anchors[leg:leg + 2]), local),
        max_payload_mass_kg=min(float(a.mass_properties.max_payload) for a in anchors),
        max_fuel_mass_kg=fuel_capacity,
        layout_fraction=fraction,
    )
    analyses = build_vehicle_analyses(
        vehicle, layout="transport", spanwise_panels=spanwise, chordwise_panels=chordwise,
        update_max_fuel_capacity=False, layout_mass_properties=model,
    )
    analyses.geometry.settings.overwrite_reference = False
    analyses.geometry.settings.compute_fuel_volume = False
    analyses.weights.print_weight_analysis_report = False
    # Use the takeoff inertia of the equivalent empty aircraft, cargo and fuel.
    # RCAIDE's wing inertia routine divides by zero for geometry-only wings.
    # Its native fuel mass and CG can still evolve through the mission.
    tank_cg = (np.asarray(tank.fuel.origin) + tank.fuel.mass_properties.center_of_gravity)[0]
    loaded_cg = (dry_cg * (oew + payload_kg) + tank_cg * fuel_kg) / vehicle.mass_properties.takeoff
    payload_inertia = payload_kg / 12 * np.diag([
        cargo.width**2 + cargo.height**2, cargo.length**2 + cargo.height**2,
        cargo.length**2 + cargo.width**2,
    ])
    takeoff_inertia = inertia + payload_inertia + (
        fuel_kg * np.asarray(tank.fuel.mass_properties.moments_of_inertia.non_dimensional_tensor)
    )
    for mass, center in ((oew + payload_kg, dry_cg), (fuel_kg, tank_cg)):
        offset = center - loaded_cg
        takeoff_inertia += mass * ((offset @ offset) * np.eye(3) - np.outer(offset, offset))
    if not np.all(np.isfinite(takeoff_inertia)) or np.min(np.linalg.eigvalsh(takeoff_inertia)) <= 0:
        raise ValueError("The loaded aircraft inertia must be finite and positive definite.")
    vehicle.mass_properties.moments_of_inertia.tensor = takeoff_inertia
    vehicle.mass_properties.moments_of_inertia.center = loaded_cg
    analyses.weights.settings.run_moments_of_inertia_analysis = False
    analyses.aerodynamics.settings.number_of_spanwise_vortices = spanwise
    analyses.aerodynamics.settings.number_of_chordwise_vortices = chordwise
    for analysis in (analyses.aerodynamics, analyses.stability):
        analysis.settings.model_fuselage = False
        analysis.settings.use_surrogate = False
    analyses.aerodynamics.settings.propeller_wake_model = False

    mission = build_standard_climb_cruise_descent_mission(
        vehicle, analyses, altitude=altitude, air_speed=speed, cruise_distance=cruise_distance,
        climb_rate=climb_rate, descent_rate=descent_rate, number_of_control_points=3,
        solver_tolerance=1.0e-6, pitch_moment_trim=True,
    )
    mission.process.initialize.commanded_lattice = _install_commanded_lattice
    inputs = {
        "fraction": fraction, "vehicle": vehicle.tag, "wing_tags": list(vehicle.wings.keys()),
        "wing_stations": {wing.tag: len(wing.segments) for wing in vehicle.wings},
        "pitch_controls": {wing.tag: list(wing.control_surfaces.keys()) for wing in vehicle.wings
                           if wing.control_surfaces},
        "reference_area_m2": float(vehicle.reference_area), "reference_chord_m": float(vehicle.reference_chord),
        "operating_empty_mass_kg": model.operating_empty_mass_kg,
        "oew_cg_m": list(model.center_of_gravity_m),
        "oew_inertia_kg_m2": [list(row) for row in model.inertia_tensor_kg_m2],
        "takeoff_cg_m": loaded_cg.tolist(), "takeoff_inertia_kg_m2": takeoff_inertia.tolist(),
        "takeoff_mass_kg": vehicle.mass_properties.takeoff, "mtow_kg": model.max_takeoff_mass_kg,
        "payload_kg": payload_kg, "fuel_kg": fuel_kg, "fuel_capacity_kg": fuel_capacity,
        "tank_sections": tank.segments_bounding_tank,
        "wing_box_envelope_m3": wing_box_volume,
        "tank_volume_m3": float(tank.volume_properties.net_volume),
        "tank_cg_m": tank_cg.tolist(),
        "engines": {engine.tag: {"origin_m": engine.origin[0],
                                "rated_takeoff_thrust_n": float(engine.rated_takeoff_thrust)}
                    for engine in network.propulsors},
        "mission_profile": {"altitude_m": altitude, "cruise_speed_m_s": speed,
                            "cruise_distance_m": cruise_distance, "climb_rate_m_s": climb_rate,
                            "descent_rate_m_s": descent_rate, "control_points": 3},
        "vlm_mesh": [spanwise, chordwise],
        "assumptions": ["concept OEW and fixed takeoff inertia", "common 737-reference engine cycle",
                        "concept wing box with capacity capped at the 737 reference value",
                        "VLM lifting geometry with no separate fuselage aerodynamic model",
                        "direct VLM per control point with native drag buildup and static stability only"],
    }
    return vehicle, mission, inputs
