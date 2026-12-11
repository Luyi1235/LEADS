"""Evaluate arbitrary positions on the default continuous layout."""

import argparse
import json
from pathlib import Path
import sys
import traceback

import numpy as np

GUI_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GUI_ROOT))

from tabs.visualize_geometry.hwb_layout_analysis import build_screening_vehicle, evaluate_fixed_condition
from tabs.visualize_geometry.hwb_layout_path import build_hwb_layout_path, build_hwb_layout_vehicles
from tabs.visualize_geometry.visualize_geometry import VisualizeGeometryWidget


def plot_scan(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fields = [
        ("CLift", r"Lift coefficient $C_L$"),
        ("CDrag_induced", r"Induced drag coefficient $C_{D_i}$"),
        ("CM", r"Pitch moment coefficient $C_M$"),
        ("static_margin_percent_mac", "Static margin (% MAC)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True, layout="constrained")
    fig.suptitle("737 → HWB → Twin-engine BWB | RCAIDE VLM screening")
    x = [row["fraction"] * 100 for row in rows]
    for (key, label), ax in zip(fields, axes.flat, strict=True):
        y = np.array([row.get(key) for row in rows], dtype=float)
        ax.plot(x, y, color="#25688e", marker=".", markersize=2)
        ax.set_ylabel(label)
        ax.axvline(50, color="#64748b", linewidth=0.7, linestyle=":")
        if key == "static_margin_percent_mac":
            ax.axhline(0, color="#374151", linewidth=0.7)
            ax.fill_between(x, y, 0, where=y < 0, color="#ca7a62", alpha=0.23)
        ax.grid(alpha=0.2)
    for ax in axes[-1]:
        ax.set_xlabel("Layout fraction (%)")
        ax.set_xlim(0, 100)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    positions = parser.add_mutually_exclusive_group(required=True)
    positions.add_argument("--fractions", nargs="+", type=float)
    positions.add_argument("--samples", type=int)
    parser.add_argument("--altitude", type=float, default=3000)
    parser.add_argument("--speed", type=float, default=150)
    parser.add_argument("--alpha", type=float, default=4)
    parser.add_argument("--spanwise", type=int, default=24)
    parser.add_argument("--chordwise", type=int, default=12)
    parser.add_argument("--trim", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    if args.samples is not None and args.samples < 2:
        parser.error("--samples must be at least 2")
    fractions = np.linspace(0, 1, args.samples) if args.samples else np.asarray(args.fractions)
    if not np.all(np.isfinite(fractions) & (fractions >= 0) & (fractions <= 1)):
        parser.error("Fractions must lie in [0, 1].")
    if args.trim and not -4 <= args.alpha <= 12:
        parser.error("The trim starting angle must lie between -4 and 12 degrees.")
    if min(args.spanwise, args.chordwise) < 2:
        parser.error("Each VLM mesh direction needs at least two panels.")

    anchors = build_hwb_layout_vehicles()
    tracks = build_hwb_layout_path(VisualizeGeometryWidget._draw_vehicle, anchors)
    directory = GUI_ROOT.parent / ".acceptance" / "generated-airfoils"
    rows = []
    fractions = sorted(set(fractions))
    for index, fraction in enumerate(fractions, 1):
        try:
            vehicle = build_screening_vehicle(anchors, tracks, fraction, directory)
            result = evaluate_fixed_condition(vehicle, altitude=args.altitude, speed=args.speed,
                                              alpha_deg=args.alpha, spanwise=args.spanwise,
                                              chordwise=args.chordwise, trim=args.trim)
        except Exception as error:
            result = {"error": str(error), "traceback": traceback.format_exc()}
            print(f"{fraction:.3%}\n{result['traceback']}", file=sys.stderr)
        rows.append({"fraction": float(fraction), **result})
        if index % 100 == 0:
            print(f"{index}/{len(fractions)} positions processed.", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "scope": "Inviscid lifting-surface screening with conceptual CG and mass.",
        "flight_condition": {"altitude_m": args.altitude, "speed_m_s": args.speed, "alpha_deg": args.alpha},
        "samples": rows,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.plot:
        plot_scan(rows, args.plot)
    count = sum("error" not in row for row in rows)
    print(f"{count}/{len(rows)} positions evaluated | {args.output}")
    return int(count < len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
