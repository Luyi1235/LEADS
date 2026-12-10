#!/usr/bin/env python
"""Render a five-point 737-to-BWB topology-aware VLM camber-sheet morph.

The plots visualize LEADS' fixed-topology VLM surfaces and activation weights.
They are not a full-thickness outer-mold-line (OML) or structural geometry.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "RCAIDE_LEADS"
ALPHAS = (0.0, 0.25, 0.50, 0.75, 1.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "validation-results" / "acceptance-visuals",
    )
    args = parser.parse_args()

    if not (UPSTREAM / "RCAIDE").is_dir():
        raise SystemExit(
            "Pinned RCAIDE submodule is missing; run "
            "'git submodule update --init --recursive'."
        )

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise SystemExit(
            "Matplotlib is required. Install with "
            "'python -m pip install -e ".[visualization]"'."
        ) from error

    sys.path.insert(0, str(UPSTREAM))
    sys.path.insert(0, str(ROOT))

    from RCAIDE.Library.Methods.Geometry.Planform.wing_planform import wing_planform
    from cross_layout_morphing.reference_cases.whole_vehicle_transition import (
        build_737_bwb_whole_vehicle_transition,
    )

    vehicle_737 = importlib.import_module("VnV.Vehicles.Boeing_737").vehicle_setup()
    vehicle_bwb = importlib.import_module("VnV.Vehicles.BWB").vehicle_setup()
    for vehicle in (vehicle_737, vehicle_bwb):
        for wing in vehicle.wings:
            wing_planform(wing)

    pair = build_737_bwb_whole_vehicle_transition(
        vehicle_737,
        vehicle_bwb,
        n_spanwise_panels=24,
        n_chordwise_panels=8,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    states = [pair.evaluate(alpha) for alpha in ALPHAS]

    figure = plt.figure(figsize=(22, 6))
    for index, (alpha, state) in enumerate(zip(ALPHAS, states), start=1):
        axis = figure.add_subplot(1, len(ALPHAS), index, projection="3d")
        plotted = []
        for patch_id, point_array in state.points.items():
            weight = float(state.activation_weights[patch_id])
            if weight <= 1.0e-8:
                continue
            points = np.asarray(point_array, dtype=float)
            if points.ndim != 3 or points.shape[-1] != 3:
                raise ValueError(
                    f"Unexpected point-array shape for patch {patch_id}: {points.shape}"
                )
            axis.plot_surface(
                points[:, :, 0],
                points[:, :, 1],
                points[:, :, 2],
                linewidth=0,
                antialiased=True,
                alpha=max(0.12, min(0.95, weight)),
            )
            plotted.append(points.reshape(-1, 3))

        if not plotted:
            raise RuntimeError(f"No active VLM surfaces were returned at alpha={alpha}.")
        all_points = np.concatenate(plotted, axis=0)
        extents = np.maximum(np.ptp(all_points, axis=0), 1.0e-3)
        axis.set_box_aspect(extents)
        axis.view_init(elev=18, azim=-60)
        axis.set_title(f"Layout fraction α={alpha:.2f}")
        axis.set_xlabel("x [m]")
        axis.set_ylabel("y [m]")
        axis.set_zlabel("z [m]")

    figure.suptitle(
        "LEADS whole-vehicle topology morph — VLM camber sheets, not full OML",
        fontsize=15,
    )
    figure.tight_layout()
    morph_path = args.output_dir / "whole_vehicle_morph_sequence.png"
    figure.savefig(morph_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    activation = {
        "alphas": list(ALPHAS),
        "patch_weights": {
            patch_id: [
                float(state.activation_weights[patch_id]) for state in states
            ]
            for patch_id in pair.transition.patch_ids
        },
        "note": (
            "Weights control VLM topology participation. They do not establish "
            "full-thickness OML continuity or structural attachment."
        ),
    }
    activation_path = args.output_dir / "topology_activation.json"
    activation_path.write_text(json.dumps(activation, indent=2), encoding="utf-8")

    figure, axis = plt.subplots(figsize=(12, 6))
    for patch_id, values in activation["patch_weights"].items():
        axis.plot(ALPHAS, values, marker="o", label=patch_id)
    axis.set_xlabel("Layout fraction α (737 → BWB)")
    axis.set_ylabel("VLM activation weight")
    axis.set_ylim(-0.05, 1.05)
    axis.set_title("Topology-aware patch activation")
    axis.grid(True, alpha=0.25)
    axis.legend(loc="best", fontsize=8, ncol=2)
    figure.tight_layout()
    activation_plot = args.output_dir / "topology_activation.png"
    figure.savefig(activation_plot, dpi=180, bbox_inches="tight")
    plt.close(figure)

    manifest = {
        "morph_plot": morph_path.name,
        "activation_plot": activation_plot.name,
        "activation_data": activation_path.name,
        "alphas": list(ALPHAS),
        "panel_resolution": {"spanwise": 24, "chordwise": 8},
        "pinned_rcaide_commit": "32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469",
        "scope": "VLM camber-sheet geometry and topology participation only.",
    }
    (args.output_dir / "visual_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
