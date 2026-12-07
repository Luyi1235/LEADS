"""Validate the fuselage VLM importer against pinned native RCAIDE nodes.

Example:
    python scripts/validate_rcaide_fuselage_adapter.py
    python scripts/validate_rcaide_fuselage_adapter.py --n-spanwise 32 --n-chordwise 10

This validates the simplified fuselage lifting-plane lattice only. It is not
an outer-mold-line or full-thickness fuselage-surface validation.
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
    parser.add_argument("--fuselage-tag", default="fuselage")
    parser.add_argument("--n-spanwise", type=int, default=24)
    parser.add_argument("--n-chordwise", type=int, default=8)
    parser.add_argument("--uniform-spacing", action="store_true")
    parser.add_argument("--atol", type=float, default=1.0e-10)
    parser.add_argument("--rtol", type=float, default=1.0e-10)
    return parser.parse_args()


def _components(container):
    return container.values() if hasattr(container, "values") else container


def main() -> int:
    args = parse_args()
    if args.n_spanwise < 1 or args.n_chordwise < 1:
        raise SystemExit("Panel counts must be positive integers.")
    if (
        not np.isfinite(args.atol)
        or not np.isfinite(args.rtol)
        or args.atol < 0.0
        or args.rtol < 0.0
    ):
        raise SystemExit("atol and rtol must be finite and non-negative.")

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

    vehicle = importlib.import_module(
        "VnV.Vehicles.Boeing_737"
    ).vehicle_setup()
    matches = [
        component
        for component in _components(vehicle.fuselages)
        if getattr(component, "tag", None) == args.fuselage_tag
    ]
    if len(matches) != 1:
        raise SystemExit(
            f"Expected exactly one fuselage tagged {args.fuselage_tag!r}; "
            f"found {len(matches)}."
        )
    fuselage = matches[0]

    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_fuseform_vortex_distribution import (
        generate_fuseform_vortex_distribution,
    )
    from cross_layout_morphing.adapters.rcaide_fuselage import (
        rcaide_fuselage_to_sectioned_surfaces,
    )
    from cross_layout_morphing.adapters.rcaide_vlm_validation import (
        _empty_native_vortex_distribution,
        compare_vlm_node_arrays,
    )

    cosine_spacing = not args.uniform_spacing
    native_distribution = _empty_native_vortex_distribution()
    generate_fuseform_vortex_distribution(
        native_distribution,
        fuselage,
        args.n_chordwise,
        args.n_spanwise,
        cosine_spacing,
    )
    imported_surfaces = rcaide_fuselage_to_sectioned_surfaces(
        fuselage,
        args.n_spanwise,
        args.n_chordwise,
        cosine_spacing=cosine_spacing,
    )

    expected_shape = (args.n_spanwise + 1, args.n_chordwise + 1)
    reports = []
    for side_index, side in enumerate(("positive", "negative")):
        native_points = np.stack(
            (
                np.asarray(native_distribution.X[side_index]).reshape(expected_shape),
                np.asarray(native_distribution.Y[side_index]).reshape(expected_shape),
                np.asarray(native_distribution.Z[side_index]).reshape(expected_shape),
            ),
            axis=-1,
        )
        report = compare_vlm_node_arrays(
            imported_surfaces[side],
            native_points,
            side=side,
            atol=args.atol,
            rtol=args.rtol,
        )
        reports.append({
            "side": report.side,
            "node_count": report.node_count,
            "max_absolute_error": report.max_absolute_error,
            "rms_error": report.rms_error,
            "absolute_tolerance": report.absolute_tolerance,
            "relative_tolerance": report.relative_tolerance,
            "passed": report.passed,
        })

    passed = all(report["passed"] for report in reports)
    print(json.dumps({
        "vehicle": getattr(vehicle, "tag", "Boeing_737"),
        "fuselage_tag": args.fuselage_tag,
        "n_spanwise_panels": args.n_spanwise,
        "n_chordwise_panels": args.n_chordwise,
        "cosine_spacing": cosine_spacing,
        "reports": reports,
        "passed": passed,
        "scope": "native simplified fuselage VLM lifting-plane nodes; not full OML",
    }, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
