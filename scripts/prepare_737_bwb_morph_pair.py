"""Build the provisional 737-to-BWB canonical VLM patch pair.

Example:
    python scripts/prepare_737_bwb_morph_pair.py
    python scripts/prepare_737_bwb_morph_pair.py --body-cutoff-tag Fuel_Wall

The output is a geometry/correspondence inventory, not a validated morph.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body-cutoff-tag", default="Cabin_Wall")
    parser.add_argument("--n-source-spanwise", type=int, default=48)
    parser.add_argument("--n-source-chordwise", type=int, default=12)
    parser.add_argument("--n-centerbody", type=int, default=16)
    parser.add_argument("--n-outer-wing", type=int, default=24)
    parser.add_argument("--n-curve", type=int, default=13)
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

    vehicle_737 = importlib.import_module(
        "VnV.Vehicles.Boeing_737"
    ).vehicle_setup()
    vehicle_bwb = importlib.import_module(
        "VnV.Vehicles.BWB"
    ).vehicle_setup()

    from cross_layout_morphing.reference_cases import build_737_bwb_reference_pair

    aligned_737, aligned_bwb, metadata = build_737_bwb_reference_pair(
        vehicle_737,
        vehicle_bwb,
        bwb_body_cutoff_segment_tag=args.body_cutoff_tag,
        n_source_spanwise_panels=args.n_source_spanwise,
        n_source_chordwise_panels=args.n_source_chordwise,
        n_span_centerbody=args.n_centerbody,
        n_span_outer_wing=args.n_outer_wing,
        n_curve=args.n_curve,
        cosine_spacing=not args.uniform_spacing,
    )

    def inventory(geometry):
        result = []
        for patch_id in geometry.patch_ids:
            patch = geometry.patches[patch_id]
            points = patch.surface.points
            result.append({
                "patch_id": patch_id,
                "role": patch.role,
                "shape": list(points.shape),
                "minimum_xyz": np.min(points.reshape(-1, 3), axis=0).tolist(),
                "maximum_xyz": np.max(points.reshape(-1, 3), axis=0).tolist(),
            })
        return result

    print(json.dumps({
        "metadata": asdict(metadata),
        "layout_737": inventory(aligned_737),
        "layout_bwb": inventory(aligned_bwb),
        "warning": (
            "This is a provisional VLM patch correspondence. Patch-edge "
            "continuity, overlap, self-intersection and aerodynamic equivalence "
            "have not been validated."
        ),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
