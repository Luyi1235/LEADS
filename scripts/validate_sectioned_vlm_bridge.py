"""Compare sectioned-patch VLM fields with the pinned native RCAIDE generator.

Example:
    python scripts/validate_sectioned_vlm_bridge.py --vehicle 737
    python scripts/validate_sectioned_vlm_bridge.py --vehicle bwb --n-spanwise 32

The RCAIDE submodule must be initialized and its dependencies installed.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vehicle", choices=("737", "bwb"), default="737")
    parser.add_argument("--n-spanwise", type=int, default=24)
    parser.add_argument("--n-chordwise", type=int, default=8)
    parser.add_argument("--uniform-spacing", action="store_true")
    parser.add_argument("--atol", type=float, default=1.0e-9)
    parser.add_argument("--rtol", type=float, default=1.0e-9)
    parser.add_argument(
        "--area-rtol", type=float, default=5.0e-3,
        help="Relative tolerance for panel-integrated area versus exact native planform area.",
    )
    return parser.parse_args()


def compare_field(native, imported, field, atol, rtol):
    native_original = np.asarray(native[field])
    imported_original = np.asarray(imported[field][0])
    native_array = native_original
    imported_array = imported_original

    # RCAIDE postprocessing stores chord_lengths with an explicit one-case
    # dimension, while the sectioned builder's case dimension is removed above.
    # Normalize only this unambiguous singleton leading dimension.
    if (
        native_array.ndim == imported_array.ndim + 1
        and native_array.shape[0] == 1
        and native_array.shape[1:] == imported_array.shape
    ):
        native_array = native_array[0]

    report = {
        "field": field,
        "absolute_tolerance": atol,
        "relative_tolerance": rtol,
        "native_shape": list(native_original.shape),
        "imported_shape": list(imported_original.shape),
        "comparison_native_shape": list(native_array.shape),
        "comparison_imported_shape": list(imported_array.shape),
    }
    if native_array.shape != imported_array.shape:
        report.update({
            "max_absolute_error": None,
            "passed": False,
        })
        return report

    difference = imported_array - native_array
    absolute_difference = np.abs(difference)
    max_error = float(np.max(absolute_difference)) if difference.size else 0.0
    max_index = (
        [int(value) for value in np.unravel_index(int(np.argmax(absolute_difference)), difference.shape)]
        if difference.size else []
    )
    report.update({
        "max_absolute_error": max_error,
        "rms_error": float(np.sqrt(np.mean(difference * difference))) if difference.size else 0.0,
        "max_error_index": max_index,
        "native_at_max_error": float(native_array[tuple(max_index)]) if max_index else None,
        "imported_at_max_error": float(imported_array[tuple(max_index)]) if max_index else None,
        "native_preview": native_array.reshape(-1)[:8].astype(float).tolist(),
        "imported_preview": imported_array.reshape(-1)[:8].astype(float).tolist(),
        "passed": bool(np.allclose(imported_array, native_array, atol=atol, rtol=rtol)),
    })
    return report

def main() -> int:
    args = parse_args()
    if args.n_spanwise < 1 or args.n_chordwise < 1:
        raise SystemExit("Panel counts must be positive integers.")
    for name, value in (("atol", args.atol), ("rtol", args.rtol), ("area-rtol", args.area_rtol)):
        if not np.isfinite(value) or value < 0.0:
            raise SystemExit(f"{name} must be finite and non-negative.")

    repository_root = Path(__file__).resolve().parents[1]
    upstream_root = repository_root / "upstream" / "RCAIDE_LEADS"
    if not (upstream_root / "RCAIDE").is_dir():
        raise SystemExit(
            "RCAIDE submodule is missing. Run "
            "'git submodule update --init --recursive' from the repository root."
        )
    sys.path.insert(0, str(upstream_root))
    if str(repository_root) not in sys.path:
        sys.path.insert(0, str(repository_root))

    module_name = (
        "VnV.Vehicles.Boeing_737"
        if args.vehicle == "737"
        else "VnV.Vehicles.BWB"
    )
    vehicle_module = importlib.import_module(module_name)
    vehicle = vehicle_module.vehicle_setup()
    from RCAIDE.Library.Methods.Geometry.Planform.wing_planform import wing_planform
    wing = vehicle.wings.main_wing
    # Initialize derived planform area and segment origins before native VLM generation.
    wing_planform(wing)

    from RCAIDE.Framework.Core import Data
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution import (
        generate_aircraft_vortex_distribution,
    )
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_wing_vortex_distribution import (
        wing_lattice_layout,
    )
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM import (
        LATTICE_FIELDS as NATIVE_LATTICE_FIELDS,
    )
    from cross_layout_morphing.adapters import (
        RCAIDE_VLM_LATTICE_FIELDS,
        rcaide_wing_to_sectioned_surface,
        sectioned_aircraft_to_vlm_distribution,
    )
    from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch

    spacing = not args.uniform_spacing
    layout = wing_lattice_layout(
        wing, args.n_chordwise, args.n_spanwise, spacing
    )
    surfaces = {
        "a_positive": SurfacePatch(
            "a_positive",
            "wing",
            rcaide_wing_to_sectioned_surface(
                wing,
                args.n_spanwise,
                args.n_chordwise,
                cosine_spacing=spacing,
                side="positive",
                layout=layout,
            ),
        )
    }
    if bool(getattr(wing, "xz_plane_symmetric", False)):
        surfaces["b_negative"] = SurfacePatch(
            "b_negative",
            "wing",
            rcaide_wing_to_sectioned_surface(
                wing,
                args.n_spanwise,
                args.n_chordwise,
                cosine_spacing=spacing,
                side="negative",
                layout=layout,
            ),
        )
    aircraft = AircraftGeometry(surfaces, name=f"{args.vehicle}_native_parity")
    vortex_lift = bool(getattr(wing, "vortex_lift", False))
    imported = sectioned_aircraft_to_vlm_distribution(
        aircraft,
        vortex_lift=vortex_lift,
    )

    settings = Data()
    settings.spanwise_cosine_spacing = spacing
    settings.number_of_spanwise_vortices = args.n_spanwise
    settings.number_of_chordwise_vortices = args.n_chordwise
    settings.number_of_fuselage_spanwise_vortices = args.n_spanwise
    settings.number_of_fuselage_chordwise_vortices = args.n_chordwise
    settings.model_fuselage = False

    native_geometry = Data()
    native_geometry.wings = [wing]
    native_geometry.fuselages = []
    native = generate_aircraft_vortex_distribution(
        native_geometry,
        settings,
        layouts={wing.tag: layout},
    )

    native_fields = set(NATIVE_LATTICE_FIELDS)
    project_fields = set(RCAIDE_VLM_LATTICE_FIELDS)
    field_contract_matches = native_fields == project_fields
    fields = list(NATIVE_LATTICE_FIELDS) + [
        "leading_edge_sweeps",
        "chord_widths",
        "Y_SW",
        "DY",
    ]
    field_reports = [
        compare_field(
            native,
            imported,
            field,
            args.atol,
            args.area_rtol if field == "wing_areas" else args.rtol,
        )
        for field in fields
    ]
    # CS is auxiliary metadata, not consumed by RCAIDE VLM. The pinned
    # upstream generator currently computes it with (cs_ws[:1] + cs_ws[1:])/2,
    # pairing every strip with the root chord rather than adjacent stations.
    cs_diagnostic = compare_field(native, imported, "CS", args.atol, args.rtol)
    cs_diagnostic["required_for_vlm"] = False
    cs_diagnostic["interpretation"] = (
        "Upstream CS uses root-chord-to-station averaging; the project field "
        "uses adjacent-station strip chord. CS is not in VLM.LATTICE_FIELDS "
        "and is not read by VLM."
    )

    topology_fields = (
        "n_sw",
        "n_cw",
        "chordwise_breaks",
        "spanwise_breaks",
        "panels_per_strip",
        "chordwise_panel_number",
        "leading_edge_indices",
        "trailing_edge_indices",
        "exposed_leading_edge_flag",
        "vortex_lift",
        "horizontal_tail",
    )
    topology_reports = []
    for field in topology_fields:
        native_array = np.asarray(native[field])
        imported_array = np.asarray(imported[field][0])
        topology_reports.append({
            "field": field,
            "passed": bool(np.array_equal(native_array, imported_array)),
            "native_shape": list(native_array.shape),
            "imported_shape": list(imported_array.shape),
        })

    passed = (
        field_contract_matches
        and all(item["passed"] for item in field_reports + topology_reports)
    )
    print(json.dumps({
        "native_field_contract_matches": field_contract_matches,
        "vehicle": args.vehicle,
        "wing_tag": getattr(wing, "tag", "main_wing"),
        "n_spanwise_panels": args.n_spanwise,
        "n_chordwise_panels": args.n_chordwise,
        "cosine_spacing": spacing,
        "native_panel_count": int(native.n_cp),
        "sectioned_panel_count": int(imported.n_cp),
        "field_reports": field_reports,
        "diagnostic_reports": [cs_diagnostic],
        "topology_reports": topology_reports,
        "passed": passed,
    }, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
