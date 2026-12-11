"""Screen a native HWB in level flight with RCAIDE's direct VLM."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from cross_layout_morphing.reference_cases.hybrid_wing_body import HWBDesign, build_hybrid_wing_body
from validate_complete_vehicle_vlm import _make_conditions, _make_settings, _make_solver_geometry


def screen(vehicle, altitude_m, speed_m_s, n_spanwise, n_chordwise):
    from types import SimpleNamespace

    from RCAIDE.Framework.Analyses.Atmospheric import US_Standard_1976
    from RCAIDE.Framework.Core import Data
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method import VLM

    atmosphere = US_Standard_1976().compute_values(altitude_m)
    density = float(atmosphere.density.item())
    mach = speed_m_s / float(atmosphere.speed_of_sound.item())
    q = 0.5 * density * speed_m_s**2
    wing = vehicle.wings.main_wing
    elevon = wing.control_surfaces.elevon
    geometry = _make_solver_geometry(Data, vehicle)
    geometry.reference_chord = float(wing.chords.mean_aerodynamic)
    settings = _make_settings(Data, SimpleNamespace(
        n_spanwise=n_spanwise,
        n_chordwise=n_chordwise,
        horizontal_tail_dynamic_pressure_ratio=1.0,
    ), spacing=True)
    weight = float(vehicle.mass_properties.takeoff) * 9.80665
    lift_target = weight / (q * geometry.reference_area)

    def coefficients(alpha_deg, elevon_deg):
        conditions = _make_conditions(Data, alpha_deg, mach, speed_m_s)
        original_deflection = elevon.deflection
        elevon.deflection = np.deg2rad(elevon_deg)
        try:
            solved = VLM(conditions, settings, geometry)
            return np.array([solved.CLift.item(), solved.CM.item(), solved.CDrag_induced.item()])
        finally:
            elevon.deflection = original_deflection

    def residual(angles):
        lift, pitch, _ = coefficients(*angles)
        return np.array([lift - lift_target, pitch])

    def jacobian(angles):
        # A finite, absolute step avoids cancellation in the native VLM.
        step = 0.1
        return np.column_stack([
            (residual(angles + change) - residual(angles - change)) / (2 * step)
            for change in np.eye(2) * step
        ])

    pitch_minus_5 = coefficients(3.0, -5.0)[1]
    pitch_plus_5 = coefficients(3.0, 5.0)[1]
    limit = 25.0  # Screening bound, not a verified actuator limit.
    trim = least_squares(residual, x0=[4.0, -5.0], bounds=([-4.0, -limit], [12.0, limit]),
                         jac=jacobian, max_nfev=25, gtol=1e-10, xtol=1e-10, ftol=1e-10)
    alpha, delta = trim.x
    lift, pitch, induced_drag = coefficients(alpha, delta)
    alpha_step = 0.25
    slopes = (coefficients(alpha + alpha_step, delta) - coefficients(alpha - alpha_step, delta))
    lift_alpha, pitch_alpha = slopes[:2] / np.deg2rad(2 * alpha_step)
    margin_percent = float(-100 * pitch_alpha / lift_alpha) if lift_alpha > 0 else None
    remaining_deg = float(limit - abs(delta))
    return {
        "mesh": [n_spanwise, n_chordwise],
        "condition": {"altitude_m": altitude_m, "true_airspeed_m_s": speed_m_s,
                      "density_kg_m3": density, "mach": mach, "dynamic_pressure_pa": q},
        "area_m2": geometry.reference_area,
        "pitch_reference_chord_mac_m": geometry.reference_chord,
        "lift_target": lift_target,
        "CL": float(lift), "CM": float(pitch), "CD_induced": float(induced_drag),
        "lift_residual_n": float((lift - lift_target) * q * geometry.reference_area),
        "pitch_residual_nm": float(pitch * q * geometry.reference_area * geometry.reference_chord),
        "alpha_deg": float(alpha), "elevon_deg": float(delta),
        "assumed_elevon_limit_deg": limit, "remaining_elevon_travel_deg": remaining_deg,
        "CL_alpha_per_rad": float(lift_alpha), "CM_alpha_per_rad": float(pitch_alpha),
        "static_margin_percent_mac": margin_percent,
        "neutral_point_x_m": None if margin_percent is None else (
            float(geometry.mass_properties.center_of_gravity[0, 0]) + margin_percent / 100 * geometry.reference_chord
        ),
        "CM_at_3deg_alpha_minus_5deg_elevon": float(pitch_minus_5),
        "CM_at_3deg_alpha_plus_5deg_elevon": float(pitch_plus_5),
        "solver_message": trim.message,
        "coefficient_residual_tolerance": 1e-6,
        "checks": {
            "lift_and_pitch_trim": bool(trim.success and np.linalg.norm(trim.fun, np.inf) <= 1e-6),
            "elevon_changes_pitch": bool(abs(pitch_plus_5 - pitch_minus_5) > 1e-4),
            "positive_static_margin": bool(margin_percent is not None and margin_percent > 0),
            "at_least_5deg_conceptual_elevon_margin": remaining_deg >= 5,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--altitude-m", type=float, default=3000.0)
    parser.add_argument("--speed-m-s", type=float, default=150.0)
    parser.add_argument("--mesh", nargs=2, type=int, action="append", metavar=("SPANWISE", "CHORDWISE"))
    parser.add_argument("--output", type=Path)
    for name, value in asdict(HWBDesign()).items():
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=value)
    args = parser.parse_args()
    design = HWBDesign(**{name: getattr(args, name) for name in asdict(HWBDesign())})
    if not (args.speed_m_s > 0 and args.altitude_m >= 0):
        parser.error("speed must be positive and altitude must be nonnegative")
    meshes = args.mesh or [(24, 12), (32, 16)]
    if any(span < 4 or chord < 4 for span, chord in meshes):
        parser.error("use at least four spanwise and four chordwise panels")
    report = {
        "vehicle": "LEADS_HWB_50_Concept",
        "model": "RCAIDE direct inviscid VLM, pitch about design CG, no propulsion wake or thrust moment",
        "design_inputs": asdict(design),
        "screening_results": [],
    }
    vehicle = build_hybrid_wing_body(design)
    for mesh in meshes:
        result = screen(vehicle, args.altitude_m, args.speed_m_s, *mesh)
        report["screening_results"].append(result)
        print(json.dumps(result, allow_nan=False), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if all(all(result["checks"].values()) for result in report["screening_results"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
