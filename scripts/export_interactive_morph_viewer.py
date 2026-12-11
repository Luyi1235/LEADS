#!/usr/bin/env python
"""Export an offline interactive 737-to-BWB geometry morph viewer.

The browser slider evaluates the same fixed-grid point interpolation and
PatchLifecycle activation functions used by LEADS. A companion 101-point scan
checks finite coordinates and basic per-patch surface quality. These are VLM
camber-sheet checks, not full-thickness OML or structural validation.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "RCAIDE_LEADS"

ROLE_COLORS = {
    "wing": "#3B82F6",
    "blended_wing_body": "#3B82F6",
    "horizontal_tail": "#F59E0B",
    "vertical_tail": "#10B981",
    "fuselage_vlm_surface": "#9CA3AF",
}


def _patch_payload(transition: Any) -> list[dict[str, Any]]:
    patches: list[dict[str, Any]] = []
    for patch_id in transition.transition.patch_ids:
        source_patch = transition.source.patches[patch_id]
        target_patch = transition.target.patches[patch_id]
        source = np.asarray(source_patch.surface.points, dtype=float)
        target = np.asarray(target_patch.surface.points, dtype=float)
        if source.shape != target.shape:
            raise ValueError(
                f"Patch {patch_id!r} endpoint grids differ: "
                f"{source.shape} != {target.shape}."
            )
        lifecycle = transition.transition.lifecycles[patch_id]
        if not np.all(np.isfinite(source)) or not np.all(np.isfinite(target)):
            raise ValueError(f"Patch {patch_id!r} has non-finite endpoint coordinates.")
        patches.append({
            "id": patch_id,
            "name": f"{source_patch.role.replace('_', ' ')} · {source_patch.side}",
            "role": source_patch.role,
            "color": ROLE_COLORS.get(source_patch.role, "#64748B"),
            "source_weight": lifecycle.source_weight,
            "target_weight": lifecycle.target_weight,
            "fade_start": lifecycle.fade_start,
            "fade_end": lifecycle.fade_end,
            "easing": lifecycle.easing,
            "source": source.tolist(),
            "target": target.tolist(),
        })
    return patches


def _scan_geometry(transition: Any, sample_count: int) -> dict[str, Any]:
    from cross_layout_morphing.geometry.sections import SectionedSurface
    from cross_layout_morphing.geometry.quality import surface_quality_metrics

    alphas = np.linspace(0.0, 1.0, sample_count)
    samples: list[dict[str, Any]] = []
    previous: dict[str, np.ndarray] | None = None
    max_step_displacement = 0.0

    for alpha in alphas:
        state = transition.evaluate(float(alpha))
        all_finite = all(
            bool(np.all(np.isfinite(np.asarray(points, dtype=float))))
            for points in state.points.values()
        )
        active_ids: list[str] = []
        invalid_ids: list[str] = []
        min_edge = float("inf")
        min_area = float("inf")
        min_normal_dot = float("inf")

        for patch_id, weight_value in state.activation_weights.items():
            weight = float(np.asarray(weight_value))
            if weight <= 1.0e-8:
                continue
            active_ids.append(patch_id)
            points = np.asarray(state.points[patch_id], dtype=float)
            if not np.all(np.isfinite(points)):
                invalid_ids.append(patch_id)
                continue
            grid = transition.source.patches[patch_id].surface
            surface = SectionedSurface(
                span_eta=grid.span_eta,
                curve_eta=grid.curve_eta,
                points=points,
                name=patch_id,
            )
            metrics = surface_quality_metrics(surface)
            min_edge = min(min_edge, metrics.minimum_edge_length)
            min_area = min(min_area, metrics.minimum_panel_area)
            if metrics.minimum_adjacent_normal_dot is not None:
                min_normal_dot = min(
                    min_normal_dot, metrics.minimum_adjacent_normal_dot
                )
            if not metrics.is_valid:
                invalid_ids.append(patch_id)

        step_displacement = 0.0
        if previous is not None:
            for patch_id, points in state.points.items():
                current = np.asarray(points, dtype=float)
                delta = np.linalg.norm(current - previous[patch_id], axis=-1)
                if delta.size:
                    step_displacement = max(
                        step_displacement, float(np.max(delta))
                    )
        max_step_displacement = max(max_step_displacement, step_displacement)
        previous = {
            patch_id: np.asarray(points, dtype=float).copy()
            for patch_id, points in state.points.items()
        }

        samples.append({
            "alpha": round(float(alpha), 8),
            "percent": round(float(alpha) * 100.0, 4),
            "all_coordinates_finite": all_finite,
            "active_patch_count": len(active_ids),
            "active_patch_ids": active_ids,
            "invalid_active_patch_ids": sorted(set(invalid_ids)),
            "minimum_edge_length_m": (
                None if min_edge == float("inf") else min_edge
            ),
            "minimum_panel_area_m2": (
                None if min_area == float("inf") else min_area
            ),
            "minimum_adjacent_normal_dot": (
                None if min_normal_dot == float("inf") else min_normal_dot
            ),
            "maximum_node_displacement_from_previous_sample_m": step_displacement,
            "basic_geometry_valid": all_finite and not invalid_ids,
        })

    invalid_samples = [
        item["percent"] for item in samples if not item["basic_geometry_valid"]
    ]
    return {
        "schema_version": 1,
        "source_layout": "Boeing 737",
        "target_layout": "BWB",
        "sample_count": sample_count,
        "sampling": "uniform alpha samples including both endpoints",
        "checks": [
            "finite coordinates",
            "active-patch collapsed-edge screening",
            "active-patch degenerate-panel screening",
            "adjacent panel-normal orientation diagnostic",
        ],
        "summary": {
            "all_coordinates_finite": all(
                item["all_coordinates_finite"] for item in samples
            ),
            "invalid_basic_geometry_sample_count": len(invalid_samples),
            "invalid_basic_geometry_percentages": invalid_samples,
            "maximum_node_displacement_between_samples_m": max_step_displacement,
            "basic_geometry_scan_pass": (
                all(item["all_coordinates_finite"] for item in samples)
                and not invalid_samples
            ),
        },
        "limitations": [
            "This scan covers LEADS fixed-grid VLM camber-sheet geometry.",
            "It does not certify full-thickness outer-mold-line continuity.",
            "It does not certify structural load paths, watertightness or self-intersection freedom.",
            "The adjacent-normal metric is diagnostic and is not by itself a failure criterion.",
        ],
        "samples": samples,
    }


def _viewer_html(payload: dict[str, Any], plotly_js: str) -> str:
    payload_json = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    payload_json = payload_json.replace("</", "<\\/")
    plotly_js = plotly_js.replace("</script", "<\\/script")

    page = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LEADS — 737 to BWB Morphing</title>
<style>
:root { color-scheme: light; font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color:#172033; background:#f4f7fb; }
* { box-sizing:border-box; }
body { margin:0; padding:22px; }
main { max-width:1440px; margin:0 auto; }
header { display:flex; justify-content:space-between; align-items:flex-start; gap:16px; margin-bottom:16px; }
h1 { font-size:23px; margin:0 0 5px; letter-spacing:-.02em; }
.subtitle { color:#64748b; font-size:13px; }
.pill { background:#e8eef8; color:#355078; padding:7px 11px; border-radius:999px; font-size:12px; white-space:nowrap; }
.card { background:white; border:1px solid #e2e8f0; border-radius:16px; box-shadow:0 8px 26px rgba(15,23,42,.05); }
.controls { padding:18px 20px 14px; }
.topline { display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:8px; }
#layoutName { font-size:14px; font-weight:700; color:#334155; }
#percent { font-size:27px; font-weight:750; font-variant-numeric:tabular-nums; letter-spacing:-.04em; }
.range-wrap { padding:5px 2px 0; }
input[type=range] { width:100%; accent-color:#2563eb; cursor:ew-resize; }
.endpoints { display:flex; justify-content:space-between; color:#475569; font-size:12px; font-weight:650; margin-top:2px; }
#plot { height:min(68vh,720px); min-height:440px; margin-top:14px; }
.meta { display:grid; grid-template-columns:1.2fr 1fr; gap:14px; margin-top:14px; }
.meta-card { padding:14px 16px; min-height:82px; }
.meta-title { font-size:12px; color:#64748b; font-weight:700; margin-bottom:7px; text-transform:uppercase; letter-spacing:.04em; }
#patchStatus { display:flex; flex-wrap:wrap; gap:6px; }
.patch { background:#f1f5f9; border:1px solid #e2e8f0; border-radius:7px; padding:4px 7px; color:#334155; font-size:11px; }
#scanStatus { font-size:13px; line-height:1.5; color:#334155; }
.note { margin:13px 3px 0; color:#64748b; font-size:11px; line-height:1.5; }
@media(max-width:760px) { body{padding:12px} header{display:block} .pill{display:inline-block;margin-top:10px} .meta{grid-template-columns:1fr} #plot{height:55vh;min-height:360px} }
</style>
</head>
<body>
<main>
<header>
  <div>
    <h1>LEADS · Cross-Layout Morphing</h1>
    <div class="subtitle">Continuous geometry transition · Boeing 737 → Blended Wing Body</div>
  </div>
  <div class="pill">Offline interactive viewer · VLM camber sheets</div>
</header>

<section class="card controls">
  <div class="topline">
    <div id="layoutName">737 reference geometry</div>
    <div id="percent">0.0%</div>
  </div>
  <div class="range-wrap">
    <input id="alphaSlider" type="range" min="0" max="100" step="0.1" value="0"
           aria-label="Morph from Boeing 737 to BWB">
  </div>
  <div class="endpoints"><span>737 · 0%</span><span>BWB · 100%</span></div>
</section>

<section class="card" id="plot"></section>

<section class="meta">
  <div class="card meta-card">
    <div class="meta-title">Patch topology participation</div>
    <div id="patchStatus"></div>
  </div>
  <div class="card meta-card">
    <div class="meta-title" id="scanTitle">Geometry continuity scan</div>
    <div id="scanStatus"></div>
  </div>
</section>
<div class="note">
  Geometry is generated by LEADS fixed-grid section-based interpolation. Patch opacity represents topology participation.
  This is a VLM camber-sheet visualization, not a full-thickness aircraft outer mold line, structural morph or flight-ready configuration.
</div>
</main>

<script>__PLOTLY_JS__</script>
<script>
const DATA = __DATA_JSON__;
const slider = document.getElementById("alphaSlider");
const percentLabel = document.getElementById("percent");
const layoutLabel = document.getElementById("layoutName");
const patchStatus = document.getElementById("patchStatus");
const scanStatus = document.getElementById("scanStatus");
const plot = document.getElementById("plot");

function lifecycleWeight(p, alpha) {
  let t = Math.max(0, Math.min(1, (alpha - p.fade_start) / (p.fade_end - p.fade_start)));
  if (p.easing === "smoothstep") t = t * t * (3 - 2 * t);
  return p.source_weight + (p.target_weight - p.source_weight) * t;
}

function morphedGrid(p, axis, alpha) {
  return p.source.map((row, i) =>
    row.map((point, j) =>
      point[axis] + alpha * (p.target[i][j][axis] - point[axis])
    )
  );
}

function makeTrace(p, alpha) {
  const weight = lifecycleWeight(p, alpha);
  return {
    type: "surface",
    name: p.name,
    x: morphedGrid(p, 0, alpha),
    y: morphedGrid(p, 1, alpha),
    z: morphedGrid(p, 2, alpha),
    showscale: false,
    showlegend: false,
    visible: weight > 1e-8,
    opacity: Math.max(0, Math.min(0.98, weight)),
    colorscale: [[0, p.color], [1, p.color]],
    cmin: 0,
    cmax: 1,
    lighting: {ambient:0.58, diffuse:0.82, specular:0.18, roughness:0.78, fresnel:0.08},
    lightposition: {x:10000, y:10000, z:10000},
    hovertemplate: p.name + "<br>x=%{x:.2f} m<br>y=%{y:.2f} m<br>z=%{z:.2f} m<extra></extra>"
  };
}

const initialAlpha = 0;
const traces = DATA.patches.map(p => makeTrace(p, initialAlpha));
const layout = {
  margin: {l:0, r:0, t:8, b:0},
  paper_bgcolor:"#ffffff",
  plot_bgcolor:"#ffffff",
  showlegend:false,
  uirevision:"leads-cross-layout-morph",
  scene: {
    aspectmode:"data",
    camera:{eye:{x:1.55,y:1.65,z:1.12}, up:{x:0,y:0,z:1}},
    xaxis:{title:"Longitudinal x [m]", range:DATA.bounds.x, backgroundcolor:"#f8fafc", gridcolor:"#e2e8f0", zerolinecolor:"#cbd5e1"},
    yaxis:{title:"Spanwise y [m]", range:DATA.bounds.y, backgroundcolor:"#f8fafc", gridcolor:"#e2e8f0", zerolinecolor:"#cbd5e1"},
    zaxis:{title:"Vertical z [m]", range:DATA.bounds.z, backgroundcolor:"#f8fafc", gridcolor:"#e2e8f0", zerolinecolor:"#cbd5e1"}
  }
};

function renderStatus(alpha) {
  const percent = alpha * 100;
  percentLabel.textContent = percent.toFixed(1) + "%";
  layoutLabel.textContent = alpha <= 1e-9 ? "737 reference geometry" :
    alpha >= 1 - 1e-9 ? "BWB reference geometry" : "Transition configuration";
  patchStatus.innerHTML = DATA.patches.map(p => {
    const w = lifecycleWeight(p, alpha);
    return '<span class="patch">' + p.name + ' · ' + (w * 100).toFixed(0) + '%</span>';
  }).join("");
}

function updateGeometry(value) {
  const alpha = Number(value) / 100;
  const xs = DATA.patches.map(p => morphedGrid(p, 0, alpha));
  const ys = DATA.patches.map(p => morphedGrid(p, 1, alpha));
  const zs = DATA.patches.map(p => morphedGrid(p, 2, alpha));
  const opacities = DATA.patches.map(p => Math.max(0, Math.min(0.98, lifecycleWeight(p, alpha))));
  const visibles = DATA.patches.map(p => lifecycleWeight(p, alpha) > 1e-8);
  const indices = DATA.patches.map((_, i) => i);
  Plotly.restyle(plot, {x:xs, y:ys, z:zs, opacity:opacities, visible:visibles}, indices);
  renderStatus(alpha);
}

const scan = DATA.scan.summary;
const scanPass = scan.basic_geometry_scan_pass;
document.getElementById("scanTitle").textContent = DATA.scan.sample_count + "-point geometry scan";
scanStatus.textContent = scanPass
  ? "PASS · " + DATA.scan.sample_count + " samples; all coordinates finite and no active-patch collapsed edges or degenerate panels detected."
  : "REVIEW · finite coordinates: " + (scan.all_coordinates_finite ? "yes" : "no") + "; invalid samples: " + scan.invalid_basic_geometry_sample_count + ". See morph_geometry_continuity_scan.json.";

Plotly.newPlot(plot, traces, layout, {
  responsive:true,
  displaylogo:false,
  scrollZoom:true,
  modeBarButtonsToRemove:["lasso3d","select3d"]
}).then(() => {
  let scheduled = false;
  let latestValue = slider.value;
  slider.addEventListener("input", () => {
    latestValue = slider.value;
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => {
      scheduled = false;
      updateGeometry(latestValue);
    });
  });
  renderStatus(0);
});
</script>
</body>
</html>"""
    return (
        page.replace("__PLOTLY_JS__", plotly_js)
        .replace("__DATA_JSON__", payload_json)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "validation-results" / "interactive-morph",
    )
    parser.add_argument("--scan-samples", type=int, default=101)
    parser.add_argument("--spanwise-panels", type=int, default=24)
    parser.add_argument("--chordwise-panels", type=int, default=8)
    args = parser.parse_args()

    if args.scan_samples < 2:
        raise SystemExit("--scan-samples must be at least 2.")
    if args.spanwise_panels < 2 or args.chordwise_panels < 2:
        raise SystemExit("Panel counts must be at least 2.")
    if not (UPSTREAM / "RCAIDE").is_dir():
        raise SystemExit(
            "Pinned RCAIDE submodule is missing; run "
            "'git submodule update --init --recursive'."
        )

    try:
        from plotly.offline import get_plotlyjs
    except ImportError as error:
        raise SystemExit(
            "Plotly is required. Install with "
            "python -m pip install -e '.[visualization]'."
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

    transition = build_737_bwb_whole_vehicle_transition(
        vehicle_737,
        vehicle_bwb,
        n_spanwise_panels=args.spanwise_panels,
        n_chordwise_panels=args.chordwise_panels,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scan = _scan_geometry(transition, args.scan_samples)
    patches = _patch_payload(transition)

    all_points = []
    for patch in patches:
        all_points.extend(
            np.asarray(patch["source"], dtype=float).reshape(-1, 3)
        )
        all_points.extend(
            np.asarray(patch["target"], dtype=float).reshape(-1, 3)
        )
    coordinates = np.concatenate(all_points, axis=0)
    lower = np.min(coordinates, axis=0)
    upper = np.max(coordinates, axis=0)
    padding = np.maximum((upper - lower) * 0.04, 0.1)

    payload = {
        "patches": patches,
        "bounds": {
            "x": [float(lower[0] - padding[0]), float(upper[0] + padding[0])],
            "y": [float(lower[1] - padding[1]), float(upper[1] + padding[1])],
            "z": [float(lower[2] - padding[2]), float(upper[2] + padding[2])],
        },
        "scan": scan,
        "panel_resolution": {
            "spanwise": args.spanwise_panels,
            "chordwise": args.chordwise_panels,
        },
    }

    scan_path = args.output_dir / "morph_geometry_continuity_scan.json"
    scan_path.write_text(
        json.dumps(scan, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    viewer_path = args.output_dir / "interactive_morph_viewer.html"
    viewer_path.write_text(
        _viewer_html(payload, get_plotlyjs()),
        encoding="utf-8",
    )

    print(json.dumps({
        "viewer": str(viewer_path),
        "scan_report": str(scan_path),
        "patch_count": len(patches),
        "scan_samples": args.scan_samples,
        "scan_summary": scan["summary"],
        "panel_resolution": payload["panel_resolution"],
        "scope": "LEADS VLM camber-sheet geometry; not full-thickness OML.",
    }, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
