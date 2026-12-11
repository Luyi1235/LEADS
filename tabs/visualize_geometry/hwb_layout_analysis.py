"""Build RCAIDE lifting surfaces from the selected continuous-layout sections."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np

from .hwb_layout_path import blend, ease


def _airfoil_file(ring, nose_index, width, ordinate, directory):
    # The two halves of the ring run TE–LE–TE. Resample each separately
    # before writing a native Selig airfoil for RCAIDE's camber calculation.
    x = (ring[:, 0] - ring[nose_index, 0]) / width
    chord = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 51)))
    branches = []
    for branch in (slice(None, nose_index + 1), slice(nose_index, None)):
        stations, order = np.unique(x[branch], return_index=True)
        branches.append(np.interp(chord, stations, ordinate[branch][order]))
    lower, upper = np.minimum(*branches), np.maximum(*branches)
    points = np.column_stack((np.r_[chord[::-1], chord[1:]], np.r_[upper[::-1], lower[1:]]))
    data = "LEADS registered section\n" + "\n".join(f"{x:.9f} {y:.9f}" for x, y in points) + "\n"
    path = directory / (sha256(data.encode("ascii")).hexdigest()[:24] + ".dat")
    if not path.exists():
        path.write_text(data, encoding="ascii")
    return str(path.resolve())


def _native_wing(template, rings, directory, *, tag, vertical, symmetric):
    import RCAIDE
    from RCAIDE.Library.Methods.Geometry.Planform import wing_planform

    wing = deepcopy(template)
    wing.tag = tag
    wing.vertical = vertical
    wing.xz_plane_symmetric = symmetric
    wing.segments_from_planform = False
    wing.segments.clear()
    wing.control_surfaces.clear()
    if "cabins" in wing:
        wing.cabins.clear()

    # A cap is a rendering primitive. The penultimate ring is the real tip.
    rings = rings[:-1]
    indices = np.argmin(rings[:, :, 0], axis=1)
    leading = rings[np.arange(len(rings)), indices].copy()
    trailing = (rings[:, 0] + rings[:, -1]) / 2
    span_axis, normal_axis = (2, 1) if vertical else (1, 2)
    # The native generator stores each section at a single span station.
    # A rotating section can have a small spanwise thickness component.
    leading[:, span_axis] = rings[:, :, span_axis].mean(axis=1)
    span_segments = np.diff(leading[:, span_axis])
    if np.any(span_segments <= 0):
        raise ValueError(f"{tag} has overlapping span stations.")
    span = leading[-1, span_axis] - leading[0, span_axis]
    wing.origin = [leading[0].tolist()]
    wing.spans.projected = span * (2 if symmetric else 1)
    chords_x = trailing[:, 0] - leading[:, 0]
    dz = trailing[:, normal_axis] - leading[:, normal_axis]
    chords = np.hypot(chords_x, dz)
    wing.chords.root = chords[0]
    wing.total_length = float(trailing[-1, 0] - leading[0, 0])
    dx = np.diff(leading[:, 0])
    quarter_chord_sweep = np.arctan2(dx + np.diff(chords) / 4, span_segments)
    dihedral = np.arctan2(np.diff(leading[:, normal_axis]), span_segments)

    for i, ring in enumerate(rings):
        segment = RCAIDE.Library.Components.Wings.Segments.Segment()
        segment.tag = f"station_{i:02d}"
        segment.percent_span_location = (leading[i, span_axis] - leading[0, span_axis]) / span
        segment.root_chord_percent = chords[i] / chords[0]
        segment.twist = (1 if vertical else -1) * np.arctan2(dz[i], chords_x[i])
        segment.sweeps.quarter_chord = quarter_chord_sweep[min(i, len(quarter_chord_sweep) - 1)]
        segment.dihedral_outboard = dihedral[min(i, len(dihedral) - 1)]
        chord_line = leading[i, normal_axis] + (ring[:, 0] - leading[i, 0]) * dz[i] / chords_x[i]
        ordinate = (ring[:, normal_axis] - chord_line) / chords[i]
        airfoil = RCAIDE.Library.Components.Airfoils.Airfoil()
        airfoil.coordinate_file = _airfoil_file(ring, indices[i], chords_x[i], ordinate, directory)
        segment.append_airfoil(airfoil)
        wing.append_segment(segment)
    wing_planform(wing)
    return wing


def build_screening_vehicle(anchors, tracks, fraction, airfoil_directory):
    """Generate a native vehicle at an arbitrary position for aerodynamic screening."""
    f = float(fraction)
    if not np.isfinite(f) or not 0 <= f <= 1:
        raise ValueError("Layout fraction must be between 0 and 1.")
    directory = Path(airfoil_directory)
    directory.mkdir(parents=True, exist_ok=True)
    leg = int(f >= 0.5)
    local = ease(2 * f - leg)
    start, end = anchors[leg:leg + 2]
    vehicle = deepcopy(start)
    vehicle.tag = f"LEADS_Layout_{f:.5f}"
    vehicle.wings.clear()
    vehicle.fuselages.clear()  # The fused outer skin has no separate VLM fuselage component.
    vehicle.booms.clear()
    vehicle.cargo_bays.clear()
    active = [t for t in tracks if t.scale_at(f) > 0]
    main_track = next(t for t in tracks if t.leg == leg and t.component == "main_wing")
    section_size = main_track.section_size
    if 0 < f < 0.5:
        skin = next(t for t in active if t.sections is not None)
        main_rings = skin.sections(local)
    else:
        main_rings = main_track.points_at(f).reshape(-1, section_size, 3)
    main = _native_wing(start.wings.main_wing, main_rings, directory,
                        tag="main_wing", vertical=False, symmetric=True)
    vehicle.append_component(main)

    template = start.wings.horizontal_stabilizer if leg == 0 else start.wings.vertical_stabilizer
    tail = next(t for t in active if t.component == "tail" and t.part.target[:, 1].mean() > 0)
    rings = tail.points_at(f).reshape(-1, section_size, 3)
    tail_wing = _native_wing(template, rings, directory, tag="layout_tail",
                             vertical=(leg == 1), symmetric=True)
    vehicle.append_component(tail_wing)
    for center in (t for t in active if t.component == "center_fin"):
        rings = center.points_at(f).reshape(-1, section_size, 3)
        # Near retirement the remnant no longer warrants a separate VLM lattice.
        if np.ptp(rings[:, :, 2]) > 0.10:
            vehicle.append_component(_native_wing(start.wings.vertical_stabilizer, rings, directory,
                                                  tag="center_fin", vertical=True, symmetric=False))

    # Folded tail pitch authority transfers to the main-wing trailing edge.
    # Keep the control geometry native so both deflections reach RCAIDE's lattice.
    if leg == 0:
        elevon = deepcopy(end.wings.main_wing.control_surfaces.elevon)
        elevon.chord_fraction *= local
        elevator = deepcopy(template.control_surfaces.elevator)
        elevator.chord_fraction *= 1 - local
        if elevator.chord_fraction >= 0.01:
            tail_wing.append_control_surface(elevator)
        if elevon.chord_fraction >= 0.01:
            main.append_control_surface(elevon)
    else:
        elevon = deepcopy(start.wings.main_wing.control_surfaces.elevon)
        elevator = end.wings.main_wing.control_surfaces.elevator
        for key in ("chord_fraction", "span_fraction_start", "span_fraction_end"):
            setattr(elevon, key, blend(getattr(elevon, key), getattr(elevator, key), local))
        main.append_control_surface(elevon)

    for propulsor, track in zip(
        (p for net in vehicle.networks for p in net.propulsors),
        (t for t in active if t.group == "Nacelles"), strict=False,
    ):
        offset = track.points_at(f).mean(axis=0) - track.part.source.mean(axis=0)
        propulsor.origin = (np.asarray(propulsor.origin) + offset).tolist()
        propulsor.nacelle.origin = (np.asarray(propulsor.nacelle.origin) + offset).tolist()
    vehicle.reference_area = float(main.areas.reference)
    vehicle.reference_span = float(main.spans.projected)
    vehicle.reference_chord = float(main.chords.mean_aerodynamic)
    vehicle.mass_properties.takeoff = blend(start.mass_properties.takeoff, end.mass_properties.takeoff, local)
    vehicle.mass_properties.center_of_gravity = blend(
        np.asarray(start.mass_properties.center_of_gravity),
        np.asarray(end.mass_properties.center_of_gravity), local,
    ).tolist()
    return vehicle


def evaluate_fixed_condition(vehicle, *, altitude=3000.0, speed=150.0, alpha_deg=4.0,
                             spanwise=24, chordwise=12, trim=False):
    """Compute inviscid RCAIDE coefficients and a local static margin."""
    from RCAIDE.Framework.Analyses.Aerodynamics import Vortex_Lattice_Method
    from RCAIDE.Framework.Analyses.Atmospheric import US_Standard_1976
    from RCAIDE.Framework.Core import Data
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method import VLM

    if not np.all(np.isfinite([altitude, speed, alpha_deg])) or speed <= 0:
        raise ValueError("The flight condition must be finite and airspeed must be positive.")
    atmosphere = US_Standard_1976().compute_values(altitude)
    speed_of_sound = atmosphere.speed_of_sound.item()
    if speed >= speed_of_sound:
        raise ValueError("Airspeed must be subsonic.")
    settings = Vortex_Lattice_Method().settings
    settings.number_of_spanwise_vortices = spanwise
    settings.number_of_chordwise_vortices = chordwise
    settings.model_fuselage = False
    settings.use_surrogate = False
    settings.propeller_wake_model = False
    geometry = Data(
        reference_area=float(vehicle.reference_area),
        reference_span=float(vehicle.wings.main_wing.spans.projected),
        reference_chord=float(vehicle.wings.main_wing.chords.mean_aerodynamic),
        mass_properties=vehicle.mass_properties, wings=vehicle.wings,
        fuselages=vehicle.fuselages, networks=[],
    )

    def solve(alpha):
        zeros = np.zeros((1, 1))
        angles = Data(alpha=np.array([[np.deg2rad(alpha)]]), beta=zeros)
        return VLM(Data(
            aerodynamics=Data(angles=angles),
            freestream=Data(mach_number=np.array([[speed / speed_of_sound]]),
                            velocity=np.array([[speed]])),
            static_stability=Data(pitch_rate=zeros, roll_rate=zeros, yaw_rate=zeros),
        ), settings, geometry)

    result = solve(alpha_deg)
    minus, plus = solve(alpha_deg - 0.25), solve(alpha_deg + 0.25)
    lift_slope = float((plus.CLift - minus.CLift).item())
    margin = float(-100 * (plus.CM - minus.CM).item() / lift_slope) if lift_slope > 0 else None
    coefficients = {name: float(getattr(result, name).item()) for name in ("CLift", "CDrag_induced", "CM")}
    if not all(np.isfinite(coefficients[name]) for name in coefficients):
        raise ValueError("RCAIDE produced nonfinite coefficients for this layout.")
    report = {"altitude_m": altitude, "speed_m_s": speed, "alpha_deg": alpha_deg,
              "vlm_mesh": [spanwise, chordwise],
              "reference_area_m2": geometry.reference_area, "reference_chord_m": geometry.reference_chord,
              **coefficients, "static_margin_percent_mac": margin}
    if trim:
        from scipy.optimize import least_squares

        controls = [surface for wing in vehicle.wings for surface in wing.control_surfaces
                    if surface.tag in {"elevon", "elevator"}]
        baseline = [surface.deflection for surface in controls]
        q = 0.5 * float(atmosphere.density.item()) * speed**2
        lift_target = float(vehicle.mass_properties.takeoff) * 9.80665 / (q * geometry.reference_area)

        def residual(variables):
            alpha, delta = variables
            for surface in controls:
                surface.deflection = np.deg2rad(delta)
            solved = solve(alpha)
            return np.array([solved.CLift.item() - lift_target, solved.CM.item()])

        def jacobian(variables):
            return np.column_stack([(residual(variables + step) - residual(variables - step)) / 0.2
                                    for step in 0.1 * np.eye(2)])

        try:
            trim_result = least_squares(residual, x0=[alpha_deg, 0], bounds=([-4, -25], [12, 25]),
                                        jac=jacobian, max_nfev=20, gtol=1e-10, ftol=1e-10, xtol=1e-10)
        finally:
            for surface, deflection in zip(controls, baseline, strict=True):
                surface.deflection = deflection
        report["trim"] = {
            "passed": bool(trim_result.success and np.max(np.abs(trim_result.fun)) <= 1e-6),
            "alpha_deg": float(trim_result.x[0]),
            "pitch_control_deg": float(trim_result.x[1]),
            "pitch_controls": [surface.tag for surface in controls],
            "lift_residual_n": float(trim_result.fun[0] * q * geometry.reference_area),
            "pitch_residual_nm": float(trim_result.fun[1] * q * geometry.reference_area * geometry.reference_chord),
            "coefficient_residual_tolerance": 1e-6,
            "message": trim_result.message,
        }
    return report
