"""Run a bounded RCAIDE Mission for a selected twin-engine path fraction."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


GUI_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GUI_ROOT))
RESIDUAL_TOLERANCE = 1.0e-5


def save_report(path, report):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def run_worker(args, path):
    import numpy as np
    from cross_layout_morphing.rcaide_mission import cruise_mission_converged
    from tabs.visualize_geometry.hwb_layout_mission import build_layout_mission
    from tabs.visualize_geometry.hwb_layout_path import build_hwb_layout_path, build_hwb_layout_vehicles
    from tabs.visualize_geometry.visualize_geometry import VisualizeGeometryWidget

    report = {"fraction": args.fraction, "status": "RUNNING", "segments": {},
              "residual_tolerance": RESIDUAL_TOLERANCE}
    save_report(path, report)
    try:
        anchors = build_hwb_layout_vehicles()
        tracks = build_hwb_layout_path(VisualizeGeometryWidget._draw_vehicle, anchors)
        vehicle, mission, inputs = build_layout_mission(
            anchors, tracks, args.fraction, GUI_ROOT.parent / ".acceptance" / "generated-airfoils",
            altitude=args.altitude, speed=args.speed, cruise_distance=args.cruise_distance,
            climb_rate=args.climb_rate, descent_rate=args.descent_rate,
            payload_kg=args.payload, fuel_kg=args.fuel, spanwise=args.spanwise, chordwise=args.chordwise,
        )
        report["inputs"] = inputs
        save_report(path, report)
        print(f"Built {vehicle.tag} | fuel {inputs['fuel_kg']:g} kg | {list(mission.segments.keys())}", flush=True)
        if args.build_only:
            report["status"] = "BUILT"
            save_report(path, report)
            return 0

        def start_segment(segment):
            report["active_segment"] = segment.tag
            save_report(path, report)
            print(f"Starting {segment.tag}", flush=True)

        def record_segment(segment):
            conditions = segment.conditions
            native = segment.state.residuals.mission

            def values(data):
                return [float(item) if np.isfinite(item) else None for item in np.ravel(data)]

            masses = values(conditions.weights.vehicle.mass)
            ranges = values(conditions.frames.inertial.aircraft_range)
            residuals = {axis: values(native[axis]) for axis in ("force_x", "force_z", "moment_y")}
            output = {
                "status": "PASS" if cruise_mission_converged(
                    mission, segment_tag=segment.tag, residual_tolerance=RESIDUAL_TOLERANCE,
                    moment_residual_tolerance=RESIDUAL_TOLERANCE, require_pitch_moment_trim=True,
                ) else "FAIL",
                "native_solver_converged": bool(segment.converged),
                "range_m": ranges,
                "mass_kg": masses,
                "cg_x_m": values(conditions.weights.vehicle.global_center_of_gravity[:, 0]),
                "cg_y_m": values(conditions.weights.vehicle.global_center_of_gravity[:, 1]),
                "cg_z_m": values(conditions.weights.vehicle.global_center_of_gravity[:, 2]),
                "static_margin_pct_mac": values(100 * conditions.static_stability.static_margin),
                "neutral_point_x_m": values(conditions.static_stability.neutral_point),
                "pitch_control_deg": values(np.rad2deg(segment.state.unknowns.mission.elevator)),
                "throttle": values(segment.state.unknowns.mission.throttle_0),
                "residuals": residuals,
            }
            plot_fields = {
                "altitude_m": ("freestream", "altitude"),
                "speed_m_s": ("freestream", "velocity"),
                "alpha_deg": ("aerodynamics", "angles", "alpha"),
                "cl": ("aerodynamics", "coefficients", "lift", "total"),
                "cd": ("aerodynamics", "coefficients", "drag", "total"),
                "cdi": ("aerodynamics", "coefficients", "drag", "induced", "total"),
                "cm": ("static_stability", "coefficients", "M"),
            }
            for label, keys in plot_fields.items():
                field = conditions
                for key in keys:
                    field = getattr(field, key, None)
                if field is not None and np.size(field) == len(ranges):
                    if label == "alpha_deg":
                        field = np.rad2deg(field)
                    output[label] = values(field)
            report["segments"][segment.tag] = output
            report.pop("active_segment", None)
            save_report(path, report)
            print(f"{segment.tag}: {output['status']}; residuals {residuals}", flush=True)

        for segment in mission.segments:
            segment.process.initialize.report_start = start_segment
            segment.process.post_process.report_segment = record_segment
        print("Running native Mission preprocessor and solver", flush=True)
        result = mission.evaluate()
        report["segments_expected"] = list(result.segments.keys())
        outputs = list(report["segments"].values())
        report["status"] = "PASS" if (
            len(outputs) == len(result.segments) and all(segment["status"] == "PASS" for segment in outputs)
        ) else "FAIL"
        if len(outputs) == len(result.segments):
            first, last = outputs[0], outputs[-1]
            if first["mass_kg"][0] is not None and last["mass_kg"][-1] is not None:
                report["fuel_burn_kg"] = first["mass_kg"][0] - last["mass_kg"][-1]
            report["range_m"] = last["range_m"][-1]
        return 0 if report["status"] == "PASS" else 1
    except Exception as error:
        report["status"] = "ERROR"
        report["error"] = str(error)
        traceback.print_exc()
        return 2
    finally:
        save_report(path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fraction", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True, help="A new run directory")
    parser.add_argument("--timeout", type=int, default=600, choices=range(1, 601), metavar="SECONDS")
    parser.add_argument("--altitude", type=float, default=3000.0)
    parser.add_argument("--speed", type=float, default=150.0)
    parser.add_argument("--cruise-distance", type=float, default=100_000.0)
    parser.add_argument("--climb-rate", type=float, default=3.0)
    parser.add_argument("--descent-rate", type=float, default=5.0)
    parser.add_argument("--payload", type=float, default=10_000.0)
    parser.add_argument("--fuel", type=float, default=8_000.0)
    parser.add_argument("--spanwise", type=int, default=24)
    parser.add_argument("--chordwise", type=int, default=12)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 0 <= args.fraction <= 1:
        parser.error("--fraction must be in [0, 1]")
    path = args.output.resolve() / "mission.json"
    if args.worker:
        return run_worker(args, path)
    args.output.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:], "--worker"]
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONUTF8": "1"}
    started = time.monotonic()
    log = path.parent / "solver.log"
    with log.open("wb") as stream:
        worker = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
        try:
            code = worker.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/PID", str(worker.pid), "/T", "/F"],
                               stdout=stream, stderr=subprocess.STDOUT, check=False)
            else:
                worker.kill()
            worker.wait(timeout=10)
            code = 124
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"fraction": args.fraction}
    if code == 124:
        report["status"] = "TIMEOUT"
    elif "status" not in report or report["status"] == "RUNNING":
        report["status"] = "ERROR"
    report["elapsed_seconds"] = round(time.monotonic() - started, 2)
    report["timeout_seconds"] = args.timeout
    report["exit_code"] = code
    save_report(path, report)
    print(f"{report['status']} {args.fraction:.1%} | {path}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
