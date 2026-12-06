"""Print the VLM patch inventory for an RCAIDE 737 or BWB reference vehicle.

Example:
    python scripts/inspect_rcaide_vehicle_vlm_geometry.py --vehicle 737
    python scripts/inspect_rcaide_vehicle_vlm_geometry.py --vehicle bwb
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vehicle", choices=("737", "bwb"), default="737")
    parser.add_argument("--n-spanwise", type=int, default=24)
    parser.add_argument("--n-chordwise", type=int, default=8)
    parser.add_argument("--uniform-spacing", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    upstream = root / "upstream" / "RCAIDE_LEADS"
    if not (upstream / "RCAIDE").is_dir():
        raise SystemExit(
            "RCAIDE submodule is missing. Run "
            "'git submodule update --init --recursive' from the repository root."
        )
    sys.path.insert(0, str(upstream))
    sys.path.insert(0, str(root))

    module_name = (
        "VnV.Vehicles.Boeing_737"
        if args.vehicle == "737"
        else "VnV.Vehicles.BWB"
    )
    vehicle = importlib.import_module(module_name).vehicle_setup()

    from RCAIDE.Library.Methods.Geometry.Planform.wing_planform import wing_planform
    for wing in vehicle.wings:
        wing_planform(wing)

    from cross_layout_morphing.adapters import rcaide_vehicle_to_vlm_geometry

    geometry = rcaide_vehicle_to_vlm_geometry(
        vehicle,
        args.n_spanwise,
        args.n_chordwise,
        cosine_spacing=not args.uniform_spacing,
    )

    inventory = []
    for patch_id in geometry.patch_ids:
        patch = geometry.patches[patch_id]
        points = patch.surface.points
        inventory.append({
            "patch_id": patch_id,
            "role": patch.role,
            "shape": list(points.shape),
            "minimum_xyz": np.min(points.reshape(-1, 3), axis=0).tolist(),
            "maximum_xyz": np.max(points.reshape(-1, 3), axis=0).tolist(),
        })

    print(json.dumps({
        "vehicle": geometry.name,
        "patch_count": len(inventory),
        "n_spanwise_panels": args.n_spanwise,
        "n_chordwise_panels": args.n_chordwise,
        "cosine_spacing": not args.uniform_spacing,
        "patches": inventory,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
