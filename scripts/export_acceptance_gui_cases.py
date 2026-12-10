#!/usr/bin/env python
"""Export pinned RCAIDE reference and screening-transition vehicles for RCAIDE GUI.

The JSON serializer is imported from RCAIDE_GUI/rcaide_io.py so the generated
files use the same typed-vehicle format as the GUI's own File > Save action.
This exports native RCAIDE Vehicle geometry; it does not serialize LEADS'
activation-weighted VLM camber-sheet morph as a full-thickness OML.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "RCAIDE_LEADS"


def _load_gui_io(gui_root: Path):
    if gui_root.is_dir():
        sys.path.insert(0, str(gui_root))
    try:
        return importlib.import_module("rcaide_io")
    except ImportError as error:
        raise SystemExit(
            "RCAIDE GUI serializer was not found. Clone leadsgroup/RCAIDE_GUI "
            f"to {gui_root}, install its GUI dependencies in this same Python "
            "environment (without replacing the pinned RCAIDE submodule), "
            "then rerun this script."
        ) from error


def _serialize_vehicle(gui_io, vehicle) -> dict:
    return {
        "rcaide_vehicle": gui_io.add_default_unit_arguments(
            gui_io.make_json_safe(gui_io._build_dict_base_with_types(vehicle))
        ),
        "config_data": [],
        "analysis_data": [],
        "mission_data": [],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "validation-results" / "rcaide-gui-cases",
    )
    parser.add_argument(
        "--gui-root",
        type=Path,
        default=ROOT.parent / "RCAIDE_GUI",
        help="Local RCAIDE_GUI source checkout containing rcaide_io.py.",
    )
    args = parser.parse_args()

    if not (UPSTREAM / "RCAIDE").is_dir():
        raise SystemExit(
            "Pinned RCAIDE submodule is missing; run "
            "'git submodule update --init --recursive'."
        )

    sys.path.insert(0, str(UPSTREAM))
    sys.path.insert(0, str(ROOT))
    gui_io = _load_gui_io(args.gui_root)

    from RCAIDE.Library.Methods.Geometry.Planform.wing_planform import wing_planform
    from cross_layout_morphing.reference_cases.mission_transition import (
        build_planform_transition_vehicle,
    )

    vehicle_737 = importlib.import_module("VnV.Vehicles.Boeing_737").vehicle_setup()
    vehicle_bwb = importlib.import_module("VnV.Vehicles.BWB").vehicle_setup()

    for vehicle in (vehicle_737, vehicle_bwb):
        for wing in vehicle.wings:
            wing_planform(wing)

    cases = [
        ("01_737_native", vehicle_737, "Pinned native 737 reference vehicle."),
    ]
    for fraction in (0.25, 0.50, 0.75):
        transition = build_planform_transition_vehicle(
            vehicle_737, vehicle_bwb, fraction=fraction
        )
        cases.append((
            f"{int(fraction * 100):02d}_transition_screening",
            transition,
            (
                f"{fraction:.0%} planform-transition screening hybrid. "
                "Retains the 737 fuselage, propulsion, landing gear, vertical "
                "tail, fuel-tank and control topology; not a full BWB OML."
            ),
        ))
    cases.append(("99_bwb_native", vehicle_bwb, "Pinned native BWB reference vehicle."))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": "RCAIDE_GUI typed JSON",
        "pinned_rcaide_commit": "32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469",
        "gui_source": "https://github.com/leadsgroup/RCAIDE_GUI",
        "cases": [],
        "limitations": [
            "The GUI displays native RCAIDE Vehicle component geometry.",
            "Intermediate transition cases are planform screening hybrids, not full-thickness OML morphs.",
            "The LEADS activation-weighted whole-vehicle VLM morph must be inspected with the LEADS morph visualizer, not inferred from these GUI files.",
        ],
    }

    for stem, vehicle, description in cases:
        output = args.output_dir / f"{stem}.json"
        output.write_text(
            json.dumps(_serialize_vehicle(gui_io, vehicle), indent=4),
            encoding="utf-8",
        )
        manifest["cases"].append({
            "file": output.name,
            "vehicle_tag": str(getattr(vehicle, "tag", stem)),
            "description": description,
        })

    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
