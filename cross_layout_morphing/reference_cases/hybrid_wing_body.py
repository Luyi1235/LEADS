"""Independent 50% hybrid wing body design for conceptual screening."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HWBDesign:
    span_m: float = 42.0
    root_chord_m: float = 24.0
    outboard_sweep_deg: float = 28.0
    tip_twist_deg: float = -3.0
    fin_height_m: float = 3.8
    elevon_chord_fraction: float = 0.27
    mass_kg: float = 80_000.0
    cg_x_m: float = 10.0


def _add_mount_loft(vehicle, tag, origin, length, height, width):
    from RCAIDE.Library.Components.Booms import Boom, Segments

    mount = Boom()
    mount.tag = tag
    mount.lengths.total = length
    mount.origin = [origin]
    for index, (fraction, height_ratio, width_ratio) in enumerate((
        (0.0, 0.12, 0.08), (0.25, 1.0, 1.0), (0.80, 1.0, 0.82), (1.0, 0.10, 0.06),
    )):
        segment = Segments.Segment()
        segment.tag = f"station_{index}"
        segment.percent_x_location = fraction
        segment.height = height * height_ratio
        segment.width = width * width_ratio
        mount.append_segment(segment)
    vehicle.append_component(mount)


def build_hybrid_wing_body(design: HWBDesign = HWBDesign(), *, donor=None):
    """Build a native Vehicle with a common set of loft and VLM stations."""
    from copy import deepcopy

    import RCAIDE
    from RCAIDE.Library.Methods.Geometry.Planform import wing_planform
    from VnV.Vehicles import BWB

    if not all(np.isfinite(value) for value in vars(design).values()):
        raise ValueError("HWB design inputs must be finite")
    if min(design.span_m, design.root_chord_m, design.fin_height_m, design.mass_kg) <= 0:
        raise ValueError("HWB dimensions and mass must be positive")
    if not 0 < design.elevon_chord_fraction < 1:
        raise ValueError("HWB elevon chord fraction must lie between zero and one")

    vehicle = BWB.vehicle_setup() if donor is None else deepcopy(donor)
    vehicle.tag = "LEADS_HWB_50_Concept"
    wing = vehicle.wings.main_wing
    wing.cabins.clear()
    vehicle.cargo_bays.clear()
    wing.segments.clear()
    wing.control_surfaces.clear()
    wing.spans.projected = design.span_m
    wing.chords.root = design.root_chord_m
    wing.total_length = design.root_chord_m
    wing.segments_from_planform = False

    stations = (
        ("centerline", 0.00, 1.000, "0018", 34, 0, 0.0),
        ("centerbody", 0.10, 0.880, "0017", 23, 0, 0.0),
        ("shoulder",   0.22, 0.665, "0015", 16, 1, 0.0),
        ("blend",      0.36, 0.435, "0013", design.outboard_sweep_deg, 3, 0.2),
        ("outer_wing", 0.65, 0.230, "2411", design.outboard_sweep_deg, 7, 0.6),
        ("tip",        1.00, 0.073, "2409", design.outboard_sweep_deg, 7, 1.0),
    )
    for tag, span, chord, code, sweep, dihedral, twist_ratio in stations:
        segment = RCAIDE.Library.Components.Wings.Segments.Segment()
        segment.tag = tag
        segment.percent_span_location = span
        segment.root_chord_percent = chord
        segment.sweeps.quarter_chord = np.deg2rad(sweep)
        segment.dihedral_outboard = np.deg2rad(dihedral)
        segment.twist = np.deg2rad(design.tip_twist_deg * twist_ratio)
        segment.thickness_to_chord = int(code[-2:]) / 100
        airfoil = RCAIDE.Library.Components.Airfoils.NACA_4_Series_Airfoil()
        airfoil.NACA_4_Series_code = code
        segment.append_airfoil(airfoil)
        wing.append_segment(segment)

    elevon = RCAIDE.Library.Components.Wings.Control_Surfaces.Elevon()
    elevon.tag = "elevon"
    elevon.span_fraction_start = 0.13
    elevon.span_fraction_end = 0.49
    elevon.chord_fraction = design.elevon_chord_fraction
    elevon.deflection = 0.0
    wing.append_control_surface(elevon)
    wing_planform(wing)
    vehicle.reference_area = float(wing.areas.reference)

    fin = vehicle.wings.vertical_stabilizer
    shoulder = wing.segments.shoulder
    shoulder_x, shoulder_y, shoulder_z = shoulder.origin[0]
    shoulder_chord = shoulder.root_chord_percent * design.root_chord_m
    fin.spans.projected = 2 * design.fin_height_m
    fin.chords.root = 0.19 * shoulder_chord
    fin.total_length = fin.chords.root
    fin.segments.root_section.dihedral_outboard = np.deg2rad(18)
    # The fin root is inside the shoulder loft and forward of its trailing edge.
    fin.origin = [[shoulder_x + 0.514 * shoulder_chord, shoulder_y,
                   shoulder_z + 0.0495 * shoulder_chord]]
    wing_planform(fin)
    fin_x, fin_y, fin_z = fin.origin[0]
    for tag, side in (("port", 1), ("starboard", -1)):
        # The aft wing skin slopes away from the VLM fin root. Close the
        # resulting external gap with a small loft under the aft root.
        _add_mount_loft(
            vehicle, f"{tag}_fin_root_fairing",
            [fin_x + 0.48 * fin.chords.root, side * fin_y, fin_z - 0.03],
            0.66 * fin.chords.root, 0.02 * shoulder_chord, 0.11 * fin.chords.root,
        )

    for network in vehicle.networks:
        if "center_propulsor" in network.propulsors:
            network.propulsors.pop("center_propulsor")
        blend = wing.segments.blend
        blend_x, blend_y, blend_z = blend.origin[0]
        blend_chord = blend.root_chord_percent * design.root_chord_m
        for propulsor, side in zip(network.propulsors, (1, -1), strict=True):
            nacelle = propulsor.nacelle
            x = blend_x + 0.26 * blend_chord
            z = blend_z - 0.06 * blend_chord - 1.35 * nacelle.diameter / 2
            origin = [[x, side * blend_y, z]]
            propulsor.origin = origin
            nacelle.origin = deepcopy(origin)
            nacelle.orientation_euler_angles = [0.0, 0.0, 0.0]
            # The pylon starts aft of the inlet and overlaps both skins.
            lower_z = z + 0.41 * nacelle.diameter
            upper_z = blend_z - 0.018 * blend_chord + 0.17 * nacelle.diameter
            _add_mount_loft(
                vehicle, f"{propulsor.tag}_pylon",
                [x + 0.18 * nacelle.length, side * blend_y, (lower_z + upper_z) / 2],
                0.78 * nacelle.length, upper_z - lower_z, 0.19 * nacelle.diameter,
            )
        for tank in network.sources:
            if hasattr(tank, "segments_bounding_tank"):
                tank.segments_bounding_tank = ["centerbody", "shoulder"]
                tank.segments_percent_chord_start = [0.23, 0.23]
                tank.segments_percent_chord_end = [0.55, 0.55]

    for gear in vehicle.landing_gears:
        gear.origin = [[4.8, 0, -0.8]] if "nose" in gear.tag else [[12.3, 3.3, -0.95]]

    if "auxiliary_power_unit" in vehicle.systems:
        vehicle.systems.auxiliary_power_unit.origin = [[0.72 * design.root_chord_m, 0.0, 0.0]]

    vehicle.mass_properties.takeoff = design.mass_kg
    vehicle.mass_properties.center_of_gravity = [[design.cg_x_m, 0.0, 0.0]]
    # The donor inertia is a placeholder for a different geometry.
    vehicle.mass_properties.moments_of_inertia.tensor = np.zeros((3, 3))
    return vehicle
