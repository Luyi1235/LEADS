"""Validate whole-vehicle wing, tail and fuselage VLM assembly against RCAIDE.

The test uses the native 737 and BWB example vehicles. It imports every
supported lifting surface, assembles a fixed-topology sectioned lattice, and
compares it with RCAIDE's own generator before comparing native VLM outputs.

The fuselage contribution is RCAIDE's simplified lifting plane, not a
full-thickness fuselage outer-mold-line. Propulsion wakes are disabled.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vehicle", choices=("737", "bwb"), required=True)
    parser.add_argument("--n-spanwise", type=int, default=24)
    parser.add_argument("--n-chordwise", type=int, default=8)
    parser.add_argument("--uniform-spacing", action="store_true")
    parser.add_argument("--alpha-deg", type=float, default=3.0)
    parser.add_argument("--mach", type=float, default=0.30)
    parser.add_argument("--speed", type=float, default=102.0)
    parser.add_argument("--horizontal-tail-dynamic-pressure-ratio", type=float, default=0.92)
    parser.add_argument("--deflection-wing", default=None)
    parser.add_argument("--deflection-control-surface", default=None)
    parser.add_argument("--deflection-deg", type=float, default=0.0)
    parser.add_argument("--atol", type=float, default=1.0e-9)
    parser.add_argument("--rtol", type=float, default=1.0e-9)
    parser.add_argument("--area-rtol", type=float, default=5.0e-3)
    return parser.parse_args()


def _compare_field(native, imported, field, *, atol, rtol):
    native_array = np.asarray(native[field])
    imported_array = np.asarray(imported[field][0])
    if (
        native_array.ndim == imported_array.ndim + 1
        and native_array.shape[0] == 1
        and native_array.shape[1:] == imported_array.shape
    ):
        native_array = native_array[0]
    report = {
        "field": field,
        "native_shape": list(native_array.shape),
        "sectioned_shape": list(imported_array.shape),
    }
    if native_array.shape != imported_array.shape:
        report.update({"max_absolute_error": None, "passed": False})
        return report
    difference = imported_array - native_array
    max_error = float(np.max(np.abs(difference))) if difference.size else 0.0
    max_index = (
        [int(value) for value in np.unravel_index(int(np.argmax(np.abs(difference))), difference.shape)]
        if difference.size else []
    )
    report.update({
        "max_absolute_error": max_error,
        "rms_error": float(np.sqrt(np.mean(difference * difference))) if difference.size else 0.0,
        "max_error_index": max_index,
        "native_at_max_error": float(native_array[tuple(max_index)]) if max_index else None,
        "sectioned_at_max_error": float(imported_array[tuple(max_index)]) if max_index else None,
        "native_preview": native_array.reshape(-1)[:10].astype(float).tolist(),
        "sectioned_preview": imported_array.reshape(-1)[:10].astype(float).tolist(),
        "passed": bool(np.allclose(imported_array, native_array, atol=atol, rtol=rtol)),
    })
    return report


def _make_conditions(Data, alpha_deg, mach, speed):
    conditions = Data()
    conditions.aerodynamics = Data()
    conditions.aerodynamics.angles = Data()
    conditions.aerodynamics.angles.alpha = np.array([[np.deg2rad(alpha_deg)]])
    conditions.aerodynamics.angles.beta = np.zeros((1, 1))
    conditions.freestream = Data()
    conditions.freestream.mach_number = np.array([[mach]], dtype=float)
    conditions.freestream.velocity = np.array([[speed]], dtype=float)
    conditions.static_stability = Data()
    conditions.static_stability.pitch_rate = np.zeros((1, 1))
    conditions.static_stability.roll_rate = np.zeros((1, 1))
    conditions.static_stability.yaw_rate = np.zeros((1, 1))
    return conditions


def _make_settings(Data, args, spacing):
    settings = Data()
    settings.spanwise_cosine_spacing = spacing
    settings.number_of_spanwise_vortices = args.n_spanwise
    settings.number_of_chordwise_vortices = args.n_chordwise
    settings.number_of_fuselage_spanwise_vortices = args.n_spanwise
    settings.number_of_fuselage_chordwise_vortices = args.n_chordwise
    settings.model_fuselage = True
    settings.leading_edge_suction_multiplier = 1.0
    settings.use_VORLAX_matrix_calculation = False
    settings.use_surrogate = False
    settings.horizontal_tail_dynamic_pressure_ratio = (
        args.horizontal_tail_dynamic_pressure_ratio
    )
    return settings


def _make_solver_geometry(Data, vehicle):
    geometry = Data()
    geometry.reference_area = float(vehicle.reference_area)
    main_wing = vehicle.wings.main_wing
    geometry.reference_span = float(main_wing.spans.projected)
    geometry.reference_chord = geometry.reference_area / geometry.reference_span
    geometry.mass_properties = Data()
    cg = np.asarray(vehicle.mass_properties.center_of_gravity, dtype=float)
    if cg.size < 3:
        raise ValueError("Vehicle center_of_gravity must contain XYZ coordinates.")
    geometry.mass_properties.center_of_gravity = cg.reshape(-1, 3)[:1]
    # RCAIDE VLM iterates geometry.wings.values() when collecting per-wing
    # coefficients, so preserve the native component containers.
    geometry.wings = vehicle.wings
    geometry.fuselages = vehicle.fuselages
    # This validation intentionally excludes propulsion wake coupling.
    geometry.networks = []
    return geometry


def main() -> int:
    args = _parse_args()
    for name, value in (
        ("atol", args.atol),
        ("rtol", args.rtol),
        ("area-rtol", args.area_rtol),
        ("speed", args.speed),
        ("mach", args.mach),
        ("horizontal-tail dynamic-pressure ratio", args.horizontal_tail_dynamic_pressure_ratio),
    ):
        if not np.isfinite(value) or value < 0.0:
            raise SystemExit(f"{name} must be finite and non-negative.")
    if args.n_spanwise < 1 or args.n_chordwise < 1:
        raise SystemExit("Panel counts must be positive.")
    if not 0.0 < args.mach < 1.0:
        raise SystemExit("This whole-vehicle VLM validation is subsonic only.")
    if args.speed <= 0.0:
        raise SystemExit("speed must be positive.")

    root = Path(__file__).resolve().parents[1]
    upstream = root / "upstream" / "RCAIDE_LEADS"
    if not (upstream / "RCAIDE").is_dir():
        raise SystemExit(
            "RCAIDE submodule is missing. Run "
            "'git submodule update --init --recursive' from the repository root."
        )
    sys.path.insert(0, str(upstream))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    module_name = (
        "VnV.Vehicles.Boeing_737"
        if args.vehicle == "737"
        else "VnV.Vehicles.BWB"
    )
    vehicle = importlib.import_module(module_name).vehicle_setup()
    if (args.deflection_wing is None) != (args.deflection_control_surface is None):
        raise SystemExit(
            "--deflection-wing and --deflection-control-surface must be supplied together."
        )
    if not np.isfinite(args.deflection_deg):
        raise SystemExit("--deflection-deg must be finite.")
    if args.deflection_wing is not None:
        if args.deflection_wing not in vehicle.wings:
            raise SystemExit(
                f"Unknown wing component {args.deflection_wing!r}."
            )
        wing = vehicle.wings[args.deflection_wing]
        if args.deflection_control_surface not in wing.control_surfaces:
            raise SystemExit(
                f"Unknown control surface {args.deflection_control_surface!r} "
                f"on wing {args.deflection_wing!r}."
            )
        wing.control_surfaces[args.deflection_control_surface].deflection = (
            np.deg2rad(args.deflection_deg)
        )

    from RCAIDE.Framework.Core import Data
    from RCAIDE.Library.Methods.Geometry.Planform.wing_planform import wing_planform
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution import (
        assemble_vortex_distribution,
        generate_aircraft_vortex_distribution,
    )
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_wing_vortex_distribution import (
        wing_lattice_layout,
    )
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM import (
        LATTICE_FIELDS as NATIVE_LATTICE_FIELDS,
        VLM,
    )
    from cross_layout_morphing.adapters import (
        RCAIDE_VLM_LATTICE_FIELDS,
        rcaide_vehicle_to_vlm_geometry,
        rcaide_vehicle_vlm_patch_order,
        sectioned_aircraft_to_vlm_distribution,
    )

    for wing in vehicle.wings:
        wing_planform(wing)

    spacing = not args.uniform_spacing
    layouts = {
        wing.tag: wing_lattice_layout(
            wing, args.n_chordwise, args.n_spanwise, spacing
        )
        for wing in vehicle.wings
    }
    imported_geometry = rcaide_vehicle_to_vlm_geometry(
        vehicle,
        args.n_spanwise,
        args.n_chordwise,
        cosine_spacing=spacing,
    )
    patch_order = rcaide_vehicle_vlm_patch_order(vehicle)
    imported = sectioned_aircraft_to_vlm_distribution(
        imported_geometry,
        n_cases=1,
        patch_order=patch_order,
    )

    settings = _make_settings(Data, args, spacing)
    native_unbatched = generate_aircraft_vortex_distribution(
        vehicle, settings, layouts=layouts
    )
    native = assemble_vortex_distribution(native_unbatched, 1)
    field_contract_matches = set(NATIVE_LATTICE_FIELDS) == set(RCAIDE_VLM_LATTICE_FIELDS)
    field_reports = []
    for field in NATIVE_LATTICE_FIELDS:
        if field == "wing_areas":
            # The pinned fuseform generator doubles the second side's area
            # because its accumulator is not reset between mirrored sides.
            # Compare all other solver fields directly and audit areas below
            # against the physically correct per-side values.
            continue
        field_reports.append(_compare_field(
            native,
            imported,
            field,
            atol=args.atol,
            rtol=args.rtol,
        ))

    topology_reports = []
    for field in (
        "n_sw",
        "n_cw",
        "chordwise_breaks",
        "spanwise_breaks",
        "panels_per_strip",
        "chordwise_panel_number",
        "leading_edge_indices",
        "trailing_edge_indices",
        "exposed_leading_edge_flag",
        "horizontal_tail",
        "vortex_lift",
        "surface_ID",
        "surface_ID_full",
    ):
        native_array = np.asarray(native[field][0])
        imported_array = np.asarray(imported[field][0])
        passed = native_array.shape == imported_array.shape and np.array_equal(
            native_array, imported_array
        )
        topology_reports.append({
            "field": field,
            "native_shape": list(native_array.shape),
            "sectioned_shape": list(imported_array.shape),
            "passed": bool(passed),
        })

    symmetric_metadata_diagnostic = {
        "native_values": np.asarray(native["symmetric_wings"][0]).astype(int).tolist(),
        "sectioned_values": np.asarray(imported["symmetric_wings"][0]).astype(int).tolist(),
        "native_shape": list(np.asarray(native["symmetric_wings"][0]).shape),
        "sectioned_shape": list(np.asarray(imported["symmetric_wings"][0]).shape),
        "required_for_vlm": False,
        "interpretation": (
            "The pinned fuseform generator appends symmetric_wings once per "
            "fuselage side and once again for the fuselage component. The "
            "sectioned model records one flag per physical component. This "
            "auxiliary array is not read by the pinned VLM solve."
        ),
    }
    native_areas_raw = np.asarray(native["wing_areas"][0], dtype=float)
    native_areas_corrected = native_areas_raw.copy()
    first_fuselage_surface = sum(
        2 if bool(getattr(wing, "xz_plane_symmetric", False)) else 1
        for wing in vehicle.wings
    )
    for fuselage_index in range(len(vehicle.fuselages)):
        negative_side_index = first_fuselage_surface + 2 * fuselage_index + 1
        native_areas_corrected[negative_side_index] *= 0.5
    sectioned_areas = np.asarray(imported["wing_areas"][0], dtype=float)
    area_error = np.abs(sectioned_areas - native_areas_corrected)
    area_relative_error = area_error / np.maximum(
        np.abs(native_areas_corrected), 1.0e-8
    )
    area_diagnostic = {
        "native_raw_areas": native_areas_raw.tolist(),
        "native_areas_after_correcting_known_fuseform_accumulator_bug": (
            native_areas_corrected.tolist()
        ),
        "sectioned_areas": sectioned_areas.tolist(),
        "max_absolute_error_after_correction": float(np.max(area_error)),
        "max_relative_error_after_correction": float(np.max(area_relative_error)),
        "relative_tolerance": args.area_rtol,
        "passed": bool(np.allclose(
            sectioned_areas,
            native_areas_corrected,
            atol=args.atol,
            rtol=args.area_rtol,
        )),
        "upstream_issue": (
            "generate_fuseform_vortex_distribution does not reset fus_h_area "
            "between the positive and negative symmetry passes; the second "
            "side's wing_areas entry is doubled. The project adapter retains "
            "the correct per-side area and does not copy this upstream defect."
            if len(vehicle.fuselages) else None
        ),
    }
    wing_area_by_patch = [
        {
            "patch_id": patch_id,
            "role": imported_geometry.patches[patch_id].role,
            "native_raw_area": float(native_areas_raw[index]),
            "native_corrected_area": float(native_areas_corrected[index]),
            "sectioned_area": float(sectioned_areas[index]),
        }
        for index, patch_id in enumerate(patch_order)
    ]

    geometry = _make_solver_geometry(Data, vehicle)
    conditions = _make_conditions(
        Data, args.alpha_deg, args.mach, args.speed
    )
    native_results = VLM(conditions, settings, geometry, VD=native)
    imported_results = VLM(conditions, settings, geometry, VD=imported)
    coefficient_reports = {}
    for field in ("CLift", "CDrag_induced", "CM"):
        native_value = float(np.asarray(getattr(native_results, field)).reshape(-1)[0])
        imported_value = float(np.asarray(getattr(imported_results, field)).reshape(-1)[0])
        absolute_error = abs(imported_value - native_value)
        relative_error = absolute_error / max(abs(native_value), 1.0e-8)
        coefficient_reports[field] = {
            "native": native_value,
            "sectioned": imported_value,
            "absolute_error": absolute_error,
            "relative_error": relative_error,
            "passed": bool(np.isclose(imported_value, native_value, atol=1.0e-8, rtol=1.0e-7)),
        }

    passed = bool(
        field_contract_matches
        and imported.n_w == native_unbatched.n_w
        and imported.n_f == native_unbatched.n_f
        and imported.n_cp == native_unbatched.n_cp
        and area_diagnostic["passed"]
        and all(item["passed"] for item in field_reports)
        and all(item["passed"] for item in topology_reports)
        and all(item["passed"] for item in coefficient_reports.values())
    )
    print(json.dumps({
        "vehicle": getattr(vehicle, "tag", args.vehicle),
        "wing_components": [
            {
                "tag": wing.tag,
                "type": type(wing).__name__,
                "horizontal_tail": type(wing).__name__ == "Horizontal_Tail",
                "vertical": bool(getattr(wing, "vertical", False)),
                "xz_plane_symmetric": bool(getattr(wing, "xz_plane_symmetric", False)),
            }
            for wing in vehicle.wings
        ],
        "fuselage_components": [fuselage.tag for fuselage in vehicle.fuselages],
        "patch_order": list(patch_order),
        "patch_count": len(imported_geometry.patch_ids),
        "native_n_w": int(native_unbatched.n_w),
        "sectioned_n_w": int(imported.n_w),
        "native_n_f": int(native_unbatched.n_f),
        "sectioned_n_f": int(imported.n_f),
        "native_panel_count": int(native_unbatched.n_cp),
        "sectioned_panel_count": int(imported.n_cp),
        "horizontal_tail_dynamic_pressure_ratio": args.horizontal_tail_dynamic_pressure_ratio,
        "control_surface_deflection": (
            None if args.deflection_wing is None else {
                "wing": args.deflection_wing,
                "control_surface": args.deflection_control_surface,
                "deflection_deg": args.deflection_deg,
            }
        ),
        "field_contract_matches": field_contract_matches,
        "field_reports": field_reports,
        "topology_reports": topology_reports,
        "symmetric_metadata_diagnostic": symmetric_metadata_diagnostic,
        "wing_area_by_patch": wing_area_by_patch,
        "area_diagnostic": area_diagnostic,
        "coefficient_reports": coefficient_reports,
        "passed": passed,
        "scope": (
            "whole-vehicle native VLM wing/tail plus simplified fuselage "
            "lifting-plane assembly; subsonic; no propulsion wakes; not full OML"
        ),
    }, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
