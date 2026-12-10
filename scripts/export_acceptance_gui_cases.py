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
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "RCAIDE_LEADS"
RCAIDE_GUI_COMMIT = "56429200e1e1a2ab0456521405e744c9e8058007"
RCAIDE_COMMIT = "32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469"


def _verify_rcaide_revision() -> str:
    try:
        actual = subprocess.check_output(
            ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Could not identify pinned RCAIDE checkout at {UPSTREAM}: {error}")
    if actual != RCAIDE_COMMIT:
        raise SystemExit(
            f"RCAIDE revision mismatch: expected {RCAIDE_COMMIT}, got {actual}. "
            "Initialize the pinned submodule revision before exporting acceptance cases."
        )
    return actual


def _verify_gui_revision(gui_root: Path) -> str:
    try:
        actual = subprocess.check_output(
            ["git", "-C", str(gui_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Could not identify RCAIDE GUI checkout revision at {gui_root}: {error}")
    if actual != RCAIDE_GUI_COMMIT:
        raise SystemExit(
            f"RCAIDE GUI revision mismatch: expected {RCAIDE_GUI_COMMIT}, got {actual}. "
            "Check out the pinned GUI commit before exporting acceptance cases."
        )
    return actual


def _patch_gui_for_pinned_rcaide(gui_root: Path) -> str:
    """Apply narrow namespace/API compatibility edits for the pinned GUI.

    The pinned RCAIDE does not export Weights.Hybrid, and its battery-module
    namespace is Sources.Batteries.Modules rather than the legacy
    Sources.Battery_Modules path used by the GUI checkout. Unsupported weight
    functionality is omitted; battery classes are redirected to their actual
    pinned RCAIDE module path.
    """
    changes = []
    weights_widget = gui_root / "tabs" / "analysis" / "widgets" / "weights_widget.py"
    if not weights_widget.is_file():
        raise SystemExit(f"Pinned RCAIDE GUI weights widget is missing: {weights_widget}")
    source = weights_widget.read_text(encoding="utf-8")
    unsupported = '        "Hybrid":                        RCAIDE.Framework.Analyses.Weights.Hybrid,\n'
    marker = "        # LEADS acceptance compatibility: pinned RCAIDE has no Hybrid weights analysis.\n"
    if unsupported in source:
        source = source.replace(unsupported, marker, 1)
        weights_widget.write_text(source, encoding="utf-8")
        changes.append("omitted_unsupported_hybrid_weights_option")
    elif marker in source:
        changes.append("omitted_unsupported_hybrid_weights_option")
    elif "RCAIDE.Framework.Analyses.Weights.Hybrid" in source:
        raise SystemExit(
            "Pinned RCAIDE GUI contains an unexpected Hybrid weights reference; "
            "review the compatibility patch before continuing."
        )

    for relative_path in (
        "tabs/geometry/widgets/powertrain/powertrain_widget.py",
        "tabs/geometry/widgets/powertrain/sources/battery_module_widget.py",
    ):
        path = gui_root / relative_path
        if not path.is_file():
            raise SystemExit(f"Pinned RCAIDE GUI powertrain widget is missing: {path}")
        source = path.read_text(encoding="utf-8")
        old_namespace = "RCAIDE.Library.Components.Powertrain.Sources.Battery_Modules."
        new_namespace = "RCAIDE.Library.Components.Powertrain.Sources.Batteries.Modules."
        if old_namespace in source:
            source = source.replace(old_namespace, new_namespace)
            path.write_text(source, encoding="utf-8")
            changes.append("updated_battery_modules_namespace")
        elif new_namespace in source:
            changes.append("updated_battery_modules_namespace")
        else:
            raise SystemExit(
                f"Expected battery-module namespace was not found in {relative_path}; "
                "review the pinned GUI/RCAIDE compatibility before continuing."
            )
    return ";".join(sorted(set(changes))) or "not_required"


def _load_gui_io(gui_root: Path):
    gui_root = gui_root.resolve()
    if gui_root.is_dir():
        sys.path.insert(0, str(gui_root))
    try:
        return importlib.import_module("rcaide_io")
    except ImportError as error:
        raise SystemExit(
            "RCAIDE GUI serializer import failed from "
            f"{gui_root}: {type(error).__name__}: {error}. "
            "Check that the pinned GUI checkout, PyQt6 runtime and RCAIDE "
            "submodule are all visible in this Python environment."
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


def _component_tags(container) -> tuple[str, ...]:
    if container is None:
        return ()
    try:
        return tuple(sorted(str(getattr(item, "tag", "")) for item in container))
    except TypeError:
        return ()


def _verify_gui_roundtrip(gui_io, output: Path, original_vehicle) -> None:
    # Exercise the same loader used by File > Open RCAIDE JSON..., rather than
    # merely checking that the exported file is valid JSON.
    gui_io.read_from_json(output.read_text(encoding="utf-8"), source_dir=str(output.parent))
    loaded = getattr(gui_io, "vehicle", None)
    if loaded is None:
        raise RuntimeError(f"RCAIDE GUI did not create a vehicle when loading {output.name}.")
    if str(getattr(loaded, "tag", "")) != str(getattr(original_vehicle, "tag", "")):
        raise RuntimeError(
            f"RCAIDE GUI round-trip changed vehicle tag for {output.name}: "
            f"{getattr(loaded, 'tag', None)!r} != {getattr(original_vehicle, 'tag', None)!r}"
        )
    for collection_name in ("wings", "fuselages", "nacelles", "networks", "landing_gears"):
        expected = _component_tags(getattr(original_vehicle, collection_name, None))
        actual = _component_tags(getattr(loaded, collection_name, None))
        if actual != expected:
            raise RuntimeError(
                f"RCAIDE GUI round-trip changed {collection_name} for {output.name}: "
                f"{actual!r} != {expected!r}"
            )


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
    rcaide_commit = _verify_rcaide_revision()
    gui_root = args.gui_root.resolve()
    gui_commit = _verify_gui_revision(gui_root)
    gui_compatibility = _patch_gui_for_pinned_rcaide(gui_root)
    gui_io = _load_gui_io(gui_root)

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
        "pinned_rcaide_commit": rcaide_commit,
        "gui_source": "https://github.com/leadsgroup/RCAIDE_GUI",
        "gui_commit": gui_commit,
        "gui_compatibility": gui_compatibility,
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
        _verify_gui_roundtrip(gui_io, output, vehicle)
        manifest["cases"].append({
            "file": output.name,
            "vehicle_tag": str(getattr(vehicle, "tag", stem)),
            "description": description,
            "gui_roundtrip_verified": True,
        })

    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
