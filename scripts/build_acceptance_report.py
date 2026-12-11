#!/usr/bin/env python
"""Build a supervisor-facing acceptance summary and metric comparison plot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAYOUTS = ("737", "transition_50pct", "BWB")
LAYOUT_LABELS = ("737", "50% transition", "BWB")
REQUIRED_DEMO_GATES = {
    "Pinned software environment",
    "737 native VLM parity",
    "BWB native VLM parity",
    "Whole-vehicle topology transition",
    "Morphed native RCAIDE Mission",
    "737 / transition / BWB baseline Mission",
    "737 / transition / BWB pitch-moment trim",
    "Native OEW mass/CG parity and inertia validity",
    "Mission / trim / mass / stability comparison metrics",
    "Acceptance morph visual exports",
    "RCAIDE GUI JSON round-trip exports",
}


def _load_json(path: Path) -> Any | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _mission_passed(report: Any) -> bool:
    if not isinstance(report, dict):
        return False
    for layout in LAYOUTS:
        item = report.get(layout)
        if not isinstance(item, dict):
            return False
        diagnostics = item.get("nodewise_trim_diagnostics", {})
        if item.get("mission_converged") is not True:
            return False
        if not isinstance(diagnostics, dict) or diagnostics.get("passed") is not True:
            return False
    return True


def _mission_comparison_metrics_present(baseline: Any, trimmed: Any) -> bool:
    """Require comparable mission, trim and stability outputs for all layouts."""
    common = ("range", "fuel_burn", "static_margin_min", "mission_force_residual_max")
    trim_required = common + ("mission_pitch_moment_residual_max", "pitch_control_deflection_max")
    for source, required in ((baseline, common), (trimmed, trim_required)):
        if not isinstance(source, dict):
            return False
        for layout in LAYOUTS:
            item = source.get(layout)
            metrics = item.get("metrics") if isinstance(item, dict) else None
            if not isinstance(metrics, dict) or item.get("mission_converged") is not True:
                return False
            for key in required:
                try:
                    value = float(metrics[key])
                except (KeyError, TypeError, ValueError):
                    return False
                if not np.isfinite(value):
                    return False
    return True


def _format_metric(value: Any, *, scale: float = 1.0, digits: int = 4) -> str:
    try:
        number = float(value) * scale
    except (TypeError, ValueError):
        return "—"
    return f"{number:.{digits}g}" if np.isfinite(number) else "—"


def _inertia_inventory_valid(inventory: dict[str, Any]) -> bool:
    """Check OEW inertia physics without comparing unlike mass bases."""
    try:
        tensor = np.asarray(
            inventory.get("inventory_oew_inertia_tensor_kg_m2"), dtype=float
        )
    except (TypeError, ValueError):
        return False
    if tensor.shape != (3, 3) or not np.all(np.isfinite(tensor)):
        return False
    scale = max(1.0, float(np.max(np.abs(tensor))))
    if not np.allclose(tensor, tensor.T, rtol=1.0e-9, atol=1.0e-10 * scale):
        return False
    try:
        principal = np.linalg.eigvalsh(0.5 * (tensor + tensor.T))
    except np.linalg.LinAlgError:
        return False
    tolerance = 1.0e-9 * scale
    if principal[0] < -tolerance:
        return False
    if principal[2] > principal[0] + principal[1] + tolerance:
        return False

    # If a native OEW-only reference becomes available, enforce its parity.
    # The current RCAIDE vehicle MOI includes dynamic Cabin/Propellant masses,
    # so the OEW tensor must instead carry an explicit non-comparable status.
    inertia_error = inventory.get("inventory_oew_inertia_delta_norm_kg_m2")
    inertia_tolerance = inventory.get("inventory_oew_inertia_tolerance_kg_m2")
    if inertia_error is not None or inertia_tolerance is not None:
        if inertia_error is None or inertia_tolerance is None:
            return False
        try:
            error = float(inertia_error)
            limit = float(inertia_tolerance)
        except (TypeError, ValueError):
            return False
        return np.isfinite(error) and np.isfinite(limit) and limit > 0.0 and error <= limit

    comparison_status = inventory.get("inertia_comparison_status")
    return (
        isinstance(comparison_status, str)
        and comparison_status.startswith("not_directly_comparable:")
    )


def _mass_inventory_passed(report: Any) -> bool:
    """Require native OEW mass/CG parity and a physically valid OEW inertia tensor."""
    if not isinstance(report, dict):
        return False
    for layout in LAYOUTS:
        item = report.get(layout)
        inventory = item.get("mass_inventory") if isinstance(item, dict) else None
        if not isinstance(inventory, dict):
            return False
        try:
            mass_delta = float(inventory["inventory_oew_mass_delta_kg"])
            mass_tol = float(inventory["inventory_oew_mass_tolerance_kg"])
            cg_error = float(inventory["inventory_to_native_oew_cg_error_m"])
            cg_tol = float(inventory["inventory_to_native_oew_cg_tolerance_m"])
        except (KeyError, TypeError, ValueError):
            return False
        if not all(np.isfinite(value) for value in (mass_delta, mass_tol, cg_error, cg_tol)):
            return False
        if mass_tol <= 0.0 or cg_tol <= 0.0:
            return False
        if abs(mass_delta) > mass_tol or abs(cg_error) > cg_tol:
            return False
        if not _inertia_inventory_valid(inventory):
            return False
    return True


def _write_plot(results: Path, output: Path, reports: dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax_vlm, ax_fuel, ax_margin, ax_mass = axes.flat

    vlm_labels, vlm_errors = [], []
    add_gate("Pinned software environment", "environment.json",
             environment_ok if environment is not None else None,
             "LEADS commit, pinned RCAIDE/GUI revisions and Python runtime recorded.")

    for layout, filename in (
        ("737", "complete-vehicle-vlm-737.json"),
        ("BWB", "complete-vehicle-vlm-bwb.json"),
    ):
        report = reports.get(filename)
        coefficients = report.get("coefficient_reports", {}) if isinstance(report, dict) else {}
        for coefficient in ("CLift", "CDrag_induced", "CM"):
            entry = coefficients.get(coefficient, {})
            error = entry.get("relative_error") if isinstance(entry, dict) else None
            if error is None:
                continue
            vlm_labels.append(f"{layout}\n{coefficient}")
            vlm_errors.append(abs(float(error)) * 100.0)
    if vlm_errors:
        ax_vlm.bar(vlm_labels, vlm_errors)
        ax_vlm.set_ylabel("Absolute relative error (%)")
        ax_vlm.set_title("Native RCAIDE vs LEADS VLM parity")
        ax_vlm.tick_params(axis="x", labelrotation=0)
    else:
        ax_vlm.text(0.5, 0.5, "VLM reports not available", ha="center", va="center")
        ax_vlm.set_axis_off()

    baseline = reports.get("layout-mission-cases.json")
    trimmed = reports.get("layout-mission-pitch-trim.json")
    fuel_series = []
    for report, label in ((baseline, "Baseline"), (trimmed, "Pitch-moment trim")):
        values = []
        for layout in LAYOUTS:
            item = report.get(layout, {}) if isinstance(report, dict) else {}
            metrics = item.get("metrics", {}) if isinstance(item, dict) else {}
            values.append(metrics.get("fuel_burn"))
        if all(value is not None for value in values):
            fuel_series.append((label, [float(value) for value in values]))
    if fuel_series:
        x = np.arange(len(LAYOUT_LABELS))
        width = 0.36
        for index, (label, values) in enumerate(fuel_series):
            ax_fuel.bar(x + (index - (len(fuel_series) - 1) / 2) * width, values,
                        width=width, label=label)
        ax_fuel.set_xticks(x, LAYOUT_LABELS)
        ax_fuel.set_ylabel("Fuel burn (kg)")
        ax_fuel.set_title("Mission fuel burn")
        ax_fuel.legend()
    else:
        ax_fuel.text(0.5, 0.5, "Mission reports not available", ha="center", va="center")
        ax_fuel.set_axis_off()

    margin_series = []
    for report, label in ((baseline, "Baseline"), (trimmed, "Pitch-moment trim")):
        values = []
        for layout in LAYOUTS:
            item = report.get(layout, {}) if isinstance(report, dict) else {}
            metrics = item.get("metrics", {}) if isinstance(item, dict) else {}
            values.append(metrics.get("static_margin_min"))
        if all(value is not None for value in values):
            margin_series.append((label, [float(value) for value in values]))
    if margin_series:
        x = np.arange(len(LAYOUT_LABELS))
        width = 0.36
        for index, (label, values) in enumerate(margin_series):
            ax_margin.bar(x + (index - (len(margin_series) - 1) / 2) * width, values,
                          width=width, label=label)
        ax_margin.set_xticks(x, LAYOUT_LABELS)
        ax_margin.set_ylabel("Minimum static margin (fraction MAC)")
        ax_margin.set_title("Mission minimum static margin")
        ax_margin.legend()
    else:
        ax_margin.text(0.5, 0.5, "Static-margin metrics not available", ha="center", va="center")
        ax_margin.set_axis_off()

    mass_report = trimmed if isinstance(trimmed, dict) else {}
    mass_deltas, mass_tolerances = [], []
    cg_errors, cg_tolerances = [], []
    for layout in LAYOUTS:
        item = mass_report.get(layout, {})
        inventory = item.get("mass_inventory", {}) if isinstance(item, dict) else {}
        mass_deltas.append(inventory.get("inventory_oew_mass_delta_kg"))
        mass_tolerances.append(inventory.get("inventory_oew_mass_tolerance_kg"))
        cg_errors.append(inventory.get("inventory_to_native_oew_cg_error_m"))
        cg_tolerances.append(inventory.get("inventory_to_native_oew_cg_tolerance_m"))
    all_parity_values = mass_deltas + mass_tolerances + cg_errors + cg_tolerances
    if all(value is not None for value in all_parity_values):
        x = np.arange(len(LAYOUT_LABELS))
        width = 0.32
        series = (
            ("Mass error / tolerance", np.abs(np.asarray(mass_deltas, dtype=float))
             / np.asarray(mass_tolerances, dtype=float), -width / 2),
            ("CG error / tolerance", np.abs(np.asarray(cg_errors, dtype=float))
             / np.asarray(cg_tolerances, dtype=float), width / 2),
        )
        for label, values, offset in series:
            ax_mass.bar(x + offset, np.maximum(values, 1.0e-20),
                        width=width, label=label)
        ax_mass.set_yscale("log")
        ax_mass.set_xticks(x, LAYOUT_LABELS)
        ax_mass.set_ylabel("Absolute error / acceptance tolerance (dimensionless)")
        ax_mass.set_title("Native OEW mass / CG parity")
        ax_mass.legend(loc="best")
    else:
        ax_mass.text(0.5, 0.5, "OEW inventory parity not available", ha="center", va="center")
        ax_mass.set_axis_off()

    figure.suptitle(
        "LEADS cross-layout acceptance metrics — pinned RCAIDE baseline",
        fontsize=15,
    )
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "validation-results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "validation-results")
    parser.add_argument("--strict", action="store_true",
                        help="Return nonzero if any required acceptance gate is not PASS.")
    args = parser.parse_args()

    names = (
        "complete-vehicle-vlm-737.json",
        "complete-vehicle-vlm-bwb.json",
        "whole-vehicle-transition.json",
        "morphed-geometry-native-mission.json",
        "activation-aware-vlm.json",
        "737-bwb-control-surface-morph.json",
        "737-bwb-stability-referenced-trim.json",
        "complete-vehicle-vlm-jax-gradient-737.json",
        "complete-vehicle-vlm-jax-gradient-bwb.json",
        "layout-mission-cases.json",
        "layout-mission-pitch-trim.json",
        "acceptance-morph-visuals-manifest.json",
        "rcaide-gui-cases-manifest.json",
        "environment.json",
    )
    reports = {name: _load_json(args.results_dir / name) for name in names}
    gates: list[tuple[str, str, str]] = []

    environment = reports.get("environment.json")
    environment_ok = (
        isinstance(environment, dict)
        and environment.get("rcaide_commit") == "32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469"
        and environment.get("rcaide_gui_commit") == "56429200e1e1a2ab0456521405e744c9e8058007"
        and bool(environment.get("leads_commit"))
        and bool(environment.get("python_version"))
    )

    def add_gate(name: str, report_name: str, passed: bool | None, detail: str) -> None:
        status = "NOT RUN" if reports.get(report_name) is None else ("PASS" if passed else "FAIL")
        gates.append((name, status, detail))

    add_gate(
        "Pinned software environment",
        "environment.json",
        environment_ok if environment is not None else None,
        "LEADS commit, pinned RCAIDE/GUI revisions and Python runtime recorded.",
    )

    for layout, filename in (
        ("737", "complete-vehicle-vlm-737.json"),
        ("BWB", "complete-vehicle-vlm-bwb.json"),
    ):
        report = reports.get(filename)
        add_gate(f"{layout} native VLM parity", filename,
                 report.get("passed") is True if isinstance(report, dict) else None,
                 "Full native wing/tail/fuselage-lifting-plane coefficient and lattice comparison.")

    transition = reports.get("whole-vehicle-transition.json")
    transition_ok = False
    if isinstance(transition, dict):
        endpoints = transition.get("endpoints", {})
        samples = transition.get("samples", [])
        expected_alpha = (0.0, 0.25, 0.5, 0.75, 1.0)
        transition_ok = (
            endpoints.get("737", {}).get("lattice_fields_match") is True
            and endpoints.get("BWB", {}).get("lattice_fields_match") is True
            and len(samples) == len(expected_alpha)
            and all(abs(float(sample.get("alpha", -1.0)) - alpha) < 1.0e-9
                    for sample, alpha in zip(samples, expected_alpha))
        )
    add_gate("Whole-vehicle topology transition", "whole-vehicle-transition.json",
             transition_ok if transition is not None else None,
             "Native endpoints plus five valid VLM camber-sheet morph samples.")

    morphed = reports.get("morphed-geometry-native-mission.json")
    fractions = morphed.get("morph_fractions", {}) if isinstance(morphed, dict) else {}
    if not isinstance(fractions, dict):
        fractions = {}
    transition_mission = fractions.get("0.50")
    transition_metrics = transition_mission.get("metrics", {}) if isinstance(transition_mission, dict) else {}
    residuals_present = isinstance(transition_metrics, dict)
    if residuals_present:
        for key in ("mission_force_residual_max", "mission_pitch_moment_residual_max"):
            try:
                residuals_present = residuals_present and np.isfinite(float(transition_metrics[key]))
            except (KeyError, TypeError, ValueError):
                residuals_present = False
    morphed_ok = (
        isinstance(transition_mission, dict)
        and transition_mission.get("mission_converged") is True
        and int(transition_mission.get("aerodynamic_vlm_calls", 0)) > 0
        and int(transition_mission.get("stability_vlm_calls", 0)) > 0
        and residuals_present
    )
    add_gate("Morphed native RCAIDE Mission", "morphed-geometry-native-mission.json",
             morphed_ok if morphed is not None else None,
             "50% transition executes a native RCAIDE climb/cruise/descent Mission with morphed aerodynamic and stability VLM paths.")

    baseline = reports.get("layout-mission-cases.json")
    add_gate("737 / transition / BWB baseline Mission", "layout-mission-cases.json",
             _mission_passed(baseline) if baseline is not None else None,
             "Climb, cruise and descent convergence with nodewise force diagnostics.")
    trimmed = reports.get("layout-mission-pitch-trim.json")
    add_gate("737 / transition / BWB pitch-moment trim", "layout-mission-pitch-trim.json",
             _mission_passed(trimmed) if trimmed is not None else None,
             "Nodewise force and pitching-moment trim diagnostics for all three layouts.")
    add_gate("Native OEW mass/CG parity and inertia validity", "layout-mission-pitch-trim.json",
             _mass_inventory_passed(trimmed) if trimmed is not None else None,
             "OEW mass and CG match native RCAIDE; the OEW inertia tensor is finite, symmetric, positive semidefinite and satisfies the principal-moment triangle inequality. Full-vehicle inertia is not compared with OEW inertia.")
    comparison_present = (
        baseline is not None and trimmed is not None
        and _mission_comparison_metrics_present(baseline, trimmed)
    )
    comparison_status = (
        "NOT RUN" if baseline is None or trimmed is None
        else ("PASS" if comparison_present else "FAIL")
    )
    gates.append((
        "Mission / trim / mass / stability comparison metrics",
        comparison_status,
        "All three layouts include range, fuel burn, static margin and force residuals; the pitch-trim run also includes moment residuals and control travel.",
    ))

    for name, filename, detail in (
        ("Activation-aware VLM", "activation-aware-vlm.json",
         "Endpoint parity and differentiable topology-aware circulation."),
        ("Control-surface morph", "737-bwb-control-surface-morph.json",
         "737 elevator to BWB elevator/elevon morph and finite-difference gradient."),
        ("Stability-referenced trim", "737-bwb-stability-referenced-trim.json",
         "Layout-dependent CG schedule, control allocation and implicit trim gradient."),
        ("737 full-vehicle VLM JAX gradient", "complete-vehicle-vlm-jax-gradient-737.json",
         "JAX gradient checked against central finite differences."),
        ("BWB full-vehicle VLM JAX gradient", "complete-vehicle-vlm-jax-gradient-bwb.json",
         "JAX gradient checked against central finite differences."),
    ):
        report = reports.get(filename)
        add_gate(name, filename,
                 report.get("passed") is True if isinstance(report, dict) else None,
                 detail)

    visual_manifest = reports.get("acceptance-morph-visuals-manifest.json")
    if visual_manifest is None:
        visual_manifest = _load_json(args.results_dir / "acceptance-visuals" / "visual_manifest.json")
    if visual_manifest is not None:
        reports["acceptance-morph-visuals-manifest.json"] = visual_manifest
    visual_ok = False
    if isinstance(visual_manifest, dict):
        visual_files = ("morph_plot", "activation_plot", "activation_data")
        visual_ok = (
            all(bool(visual_manifest.get(key)) for key in visual_files)
            and all(
                (args.results_dir / "acceptance-visuals" / visual_manifest[key]).is_file()
                for key in visual_files
            )
            and (args.results_dir / "acceptance-visuals" / "visual_manifest.json").is_file()
        )
    add_gate("Acceptance morph visual exports", "acceptance-morph-visuals-manifest.json",
             visual_ok if visual_manifest is not None else None,
             "Five-point 737-to-BWB VLM camber-sheet sequence and activation-weight plot/data.")

    gui_manifest = reports.get("rcaide-gui-cases-manifest.json")
    if gui_manifest is None:
        gui_manifest = _load_json(args.results_dir / "rcaide-gui-cases" / "manifest.json")
    if gui_manifest is not None:
        reports["rcaide-gui-cases-manifest.json"] = gui_manifest
    gui_ok = (
        isinstance(gui_manifest, dict)
        and gui_manifest.get("gui_commit") == "56429200e1e1a2ab0456521405e744c9e8058007"
        and gui_manifest.get("pinned_rcaide_commit") == "32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469"
        and gui_manifest.get("gui_compatibility") == (
            "omitted_unsupported_hybrid_weights_option;updated_battery_modules_namespace"
        )
        and len(gui_manifest.get("cases", [])) == 5
        and all(item.get("gui_roundtrip_verified") is True
                and (args.results_dir / "rcaide-gui-cases" / item["file"]).is_file()
                for item in gui_manifest.get("cases", []))
    )
    add_gate("RCAIDE GUI JSON round-trip exports", "rcaide-gui-cases-manifest.json",
             gui_ok if gui_manifest is not None else None,
             "Five pinned native/screening cases loaded through the GUI deserializer.")

    plot_path = args.output_dir / "metric_comparisons.png"
    _write_plot(args.results_dir, plot_path, reports)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# LEADS acceptance report",
        "",
        "Pinned RCAIDE baseline: `32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469`.",
        "",
    ]
    if isinstance(environment, dict):
        lines.extend([
            f"- LEADS commit: `{environment.get('leads_commit', 'unknown')}`",
            f"- RCAIDE GUI commit: `{environment.get('rcaide_gui_commit', 'unknown')}`",
            f"- Python: `{environment.get('python_version', 'unknown')}`",
            "",
        ])
    lines.extend([
        "| Gate | Status | Evidence scope |",
        "|---|---|---|",
    ])
    lines.extend(f"| {name} | **{status}** | {detail} |" for name, status, detail in gates)
    lines.extend([
        "",
        "## Six demonstration objectives",
        "",
        "1. Open native RCAIDE GUI cases for 737, 25%, 50%, 75% transition and BWB.",
        "2. Show the five-stage 737-to-BWB VLM camber-sheet morph.",
        "3. Show patch activation-weight curves and machine-readable data.",
        "4. Compare native RCAIDE and LEADS sectioned VLM coefficients.",
        "5. Execute a native RCAIDE Mission at the 50% transition with morphed VLM and stability callbacks.",
        "6. Compare mission range, fuel burn, force/pitch-moment trim, static margin and OEW mass properties.",
        "",
        "## Mission, trim and stability comparison",
        "",
        "| Layout | Case | Range (km) | Fuel burn (kg) | Min static margin (% MAC) | Max normalized force residual | Max normalized pitch-moment residual | Max control deflection (deg) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for layout, label in zip(LAYOUTS, LAYOUT_LABELS):
        for mission_report, case_label in ((baseline, "Baseline"), (trimmed, "Pitch-moment trim")):
            item = mission_report.get(layout, {}) if isinstance(mission_report, dict) else {}
            metrics = item.get("metrics", {}) if isinstance(item, dict) else {}
            lines.append(
                f"| {label} | {case_label} | "
                f"{_format_metric(metrics.get('range'), scale=1.0 / 1000.0)} | "
                f"{_format_metric(metrics.get('fuel_burn'))} | "
                f"{_format_metric(metrics.get('static_margin_min'), scale=100.0)} | "
                f"{_format_metric(metrics.get('mission_force_residual_max'))} | "
                f"{_format_metric(metrics.get('mission_pitch_moment_residual_max'))} | "
                f"{_format_metric(metrics.get('pitch_control_deflection_max'), scale=180.0 / np.pi)} |"
            )
    lines.extend([
        "",
        "Residuals are RCAIDE normalized mission residuals, not dimensional forces or moments. Static margin is shown as percent MAC; negative values are reported as computed, not silently treated as stable.",
        "",
        "## OEW mass-property comparison",
        "",
        "| Layout | Inventory OEW (kg) | Native OEW (kg) | Mass delta (kg) | CG error (m) | OEW inertia check |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for layout, label in zip(LAYOUTS, LAYOUT_LABELS):
        item = trimmed.get(layout, {}) if isinstance(trimmed, dict) else {}
        inventory = item.get("mass_inventory", {}) if isinstance(item, dict) else {}
        if not isinstance(inventory, dict):
            inventory = {}
        inertia_label = "valid" if _inertia_inventory_valid(inventory) else "missing/invalid"
        lines.append(
            f"| {label} | {_format_metric(inventory.get('operating_empty_mass_kg'))} | "
            f"{_format_metric(inventory.get('native_operating_empty_mass_kg'))} | "
            f"{_format_metric(inventory.get('inventory_oew_mass_delta_kg'))} | "
            f"{_format_metric(inventory.get('inventory_to_native_oew_cg_error_m'))} | {inertia_label} |"
        )
    lines.extend([
        "",
        "OEW inertia is checked for physical admissibility. It is not compared with RCAIDE full-vehicle inertia because that tensor includes dynamic Cabin/Propellant descendants excluded from the OEW inventory.",
        "",
        "## VLM coefficient parity",
        "",
        "| Layout | Coefficient | RCAIDE native | LEADS sectioned | Absolute error | Relative error |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for layout, filename in (("737", "complete-vehicle-vlm-737.json"), ("BWB", "complete-vehicle-vlm-bwb.json")):
        vlm_report = reports.get(filename)
        coefficient_reports = vlm_report.get("coefficient_reports", {}) if isinstance(vlm_report, dict) else {}
        if not isinstance(coefficient_reports, dict):
            coefficient_reports = {}
        for coefficient in ("CLift", "CDrag_induced", "CM"):
            entry = coefficient_reports.get(coefficient, {})
            if not isinstance(entry, dict):
                entry = {}
            lines.append(
                f"| {layout} | {coefficient} | "
                f"{_format_metric(entry.get('native'), digits=7)} | "
                f"{_format_metric(entry.get('sectioned'), digits=7)} | "
                f"{_format_metric(entry.get('absolute_error'), digits=4)} | "
                f"{_format_metric(entry.get('relative_error'), scale=100.0)}% |"
            )
    lines.extend([
        "",
        "## Metric comparison",
        "",
        "![Acceptance metric comparisons](metric_comparisons.png)",
        "",
        "## Interpretation limits",
        "",
        "- The cross-layout morph is a VLM camber-sheet and topology-participation model, not a full-thickness OML or structural morph.",
        "- The 50% transition is a screening hybrid, not a validated BWB aircraft.",
        "- Native VLM parity is inviscid and limited to the documented reference conditions; it does not validate wake coupling, viscous drag, aeroelasticity or certification.",
        "- OEW mass and CG are checked against native RCAIDE. The OEW inertia tensor is checked for physical admissibility, but is not compared with full-vehicle inertia that includes dynamic Cabin/Propellant components; this is not an independently validated structural mass model.",
        "",
        "A gate is PASS only when its report exists and its numerical acceptance predicate is satisfied. Missing evidence is NOT RUN, never PASS.",
        "",
        "The --strict flag blocks only on the six-demo required evidence gates. JAX-gradient, control-allocation and other research diagnostics remain visible but are optional for this presentation stage.",
    ])
    report_path = args.output_dir / "acceptance-report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    strict_failures = [
        name for name, status, _ in gates
        if name in REQUIRED_DEMO_GATES and status != "PASS"
    ]
    print(json.dumps({
        "report": str(report_path),
        "plot": str(plot_path),
        "gate_counts": {
            status: sum(item[1] == status for item in gates)
            for status in ("PASS", "FAIL", "NOT RUN")
        },
        "strict_required_gates": sorted(REQUIRED_DEMO_GATES),
        "strict_failures": strict_failures,
    }, indent=2))
    if args.strict and strict_failures:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
