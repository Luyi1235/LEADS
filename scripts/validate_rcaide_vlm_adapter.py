"""Run a node-by-node comparison against the pinned RCAIDE VLM generator.

Example:
    python scripts/validate_rcaide_vlm_adapter.py --vehicle 737
    python scripts/validate_rcaide_vlm_adapter.py --vehicle bwb --n-spanwise 32

The RCAIDE submodule must be initialized and its dependencies installed.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import asdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vehicle", choices=("737", "bwb"), default="737")
    parser.add_argument("--n-spanwise", type=int, default=24)
    parser.add_argument("--n-chordwise", type=int, default=8)
    parser.add_argument("--uniform-spacing", action="store_true")
    parser.add_argument("--atol", type=float, default=1.0e-10)
    parser.add_argument("--rtol", type=float, default=1.0e-10)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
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
    wing_planform(wing)

    from cross_layout_morphing.adapters import validate_rcaide_wing_vlm_nodes

    sides = ["positive"]
    if bool(getattr(wing, "xz_plane_symmetric", False)):
        sides.append("negative")

    reports = []
    for side in sides:
        report = validate_rcaide_wing_vlm_nodes(
            wing,
            args.n_spanwise,
            args.n_chordwise,
            cosine_spacing=not args.uniform_spacing,
            side=side,
            atol=args.atol,
            rtol=args.rtol,
        )
        reports.append(asdict(report))

    print(json.dumps({
        "vehicle": args.vehicle,
        "wing_tag": getattr(wing, "tag", "main_wing"),
        "n_spanwise_panels": args.n_spanwise,
        "n_chordwise_panels": args.n_chordwise,
        "cosine_spacing": not args.uniform_spacing,
        "reports": reports,
        "passed": all(report["passed"] for report in reports),
    }, indent=2))

    return 0 if all(report["passed"] for report in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
