"""Export the screened HWB as an ordinary RCAIDE GUI aircraft."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from cross_layout_morphing.reference_cases.hybrid_wing_body import HWBDesign, build_hybrid_wing_body
from export_acceptance_gui_cases import _load_gui_io, _serialize_vehicle, _verify_gui_roundtrip


AIRCRAFT_NAME = "LEADS - 50% Hybrid Wing Body.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gui-root", type=Path, required=True)
    for name, value in asdict(HWBDesign()).items():
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=value)
    args = parser.parse_args()
    design = HWBDesign(**{name: getattr(args, name) for name in asdict(HWBDesign())})
    vehicle = build_hybrid_wing_body(design)
    gui_root = args.gui_root.resolve()
    gui_io = _load_gui_io(gui_root)
    path = gui_root / "app_data" / "aircraft" / AIRCRAFT_NAME
    document = _serialize_vehicle(gui_io, vehicle)
    text = json.dumps(document, indent=2, allow_nan=False) + "\n"
    pending = path.with_suffix(".json.tmp")
    try:
        pending.write_text(text, encoding="utf-8")
        _verify_gui_roundtrip(gui_io, pending, vehicle)
        loaded = gui_io.vehicle
        np.testing.assert_allclose(loaded.mass_properties.center_of_gravity,
                                   vehicle.mass_properties.center_of_gravity)
        np.testing.assert_allclose(loaded.reference_area, vehicle.reference_area)
        original_wing = vehicle.wings.main_wing
        loaded_wing = loaded.wings.main_wing
        assert tuple(loaded_wing.segments.keys()) == tuple(original_wing.segments.keys())
        for tag, source in original_wing.segments.items():
            segment = loaded_wing.segments[tag]
            assert segment.airfoil.NACA_4_Series_code == source.airfoil.NACA_4_Series_code
            assert np.isclose(segment.root_chord_percent, source.root_chord_percent)
        assert np.isclose(loaded_wing.control_surfaces.elevon.chord_fraction,
                          original_wing.control_surfaces.elevon.chord_fraction)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    print(path)


if __name__ == "__main__":
    main()
