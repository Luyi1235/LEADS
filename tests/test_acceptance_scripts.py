from pathlib import Path
import ast


ROOT = Path(__file__).resolve().parents[1]


def test_acceptance_export_scripts_are_syntactically_valid():
    for relative_path in (
        "scripts/export_acceptance_gui_cases.py",
        "scripts/export_acceptance_morph_visuals.py",
        "scripts/build_acceptance_report.py",
    ):
        source = (ROOT / relative_path).read_text(encoding="utf-8")
        ast.parse(source, filename=relative_path)

def test_gui_compatibility_patch_tracks_pinned_rcaide_api_differences(tmp_path):
    from scripts.export_acceptance_gui_cases import _patch_gui_for_pinned_rcaide

    weights_widget = tmp_path / "tabs" / "analysis" / "widgets" / "weights_widget.py"
    powertrain_widget = tmp_path / "tabs" / "geometry" / "widgets" / "powertrain" / "powertrain_widget.py"
    battery_widget = (
        tmp_path / "tabs" / "geometry" / "widgets" / "powertrain"
        / "sources" / "battery_module_widget.py"
    )
    for path in (weights_widget, powertrain_widget, battery_widget):
        path.parent.mkdir(parents=True, exist_ok=True)

    weights_widget.write_text(
        '    _CLASS_MAP = {\n'
        '        "Conventional Transport": RCAIDE.Framework.Analyses.Weights.Conventional_Transport,\n'
        '        "Hybrid":                        RCAIDE.Framework.Analyses.Weights.Hybrid,\n'
        '    }\n',
        encoding="utf-8",
    )
    powertrain_widget.write_text(
        "_Battery = RCAIDE.Library.Components.Powertrain.Sources.Battery_Modules.Generic_Battery_Module\n",
        encoding="utf-8",
    )
    battery_widget.write_text(
        "_BATTERY = RCAIDE.Library.Components.Powertrain.Sources.Battery_Modules.Lithium_Air\n",
        encoding="utf-8",
    )

    status = _patch_gui_for_pinned_rcaide(tmp_path)
    patched_weights = weights_widget.read_text(encoding="utf-8")
    patched_powertrain = powertrain_widget.read_text(encoding="utf-8")
    patched_battery = battery_widget.read_text(encoding="utf-8")

    assert status == (
        "omitted_unsupported_hybrid_weights_option;updated_battery_modules_namespace"
    )
    assert "RCAIDE.Framework.Analyses.Weights.Hybrid" not in patched_weights
    assert "LEADS acceptance compatibility" in patched_weights
    assert "Sources.Battery_Modules" not in patched_powertrain
    assert "Sources.Batteries.Modules.Generic_Battery_Module" in patched_powertrain
    assert "Sources.Battery_Modules" not in patched_battery
    assert "Sources.Batteries.Modules.Lithium_Air" in patched_battery
    assert _patch_gui_for_pinned_rcaide(tmp_path) == status



def _acceptance_mass_inventory_report(
    *,
    mass_delta=1.0e-11,
    cg_error=2.0e-17,
    inertia_tensor=None,
):
    if inertia_tensor is None:
        inertia_tensor = [
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 2.0],
        ]
    inventory = {
        "inventory_oew_mass_delta_kg": mass_delta,
        "inventory_oew_mass_tolerance_kg": 1.0e-6,
        "inventory_to_native_oew_cg_error_m": cg_error,
        "inventory_to_native_oew_cg_tolerance_m": 1.0e-6,
        "inventory_oew_inertia_tensor_kg_m2": inertia_tensor,
        "inertia_comparison_status": (
            "not_directly_comparable: native full-vehicle inertia includes "
            "dynamic Cabin/Propellant components"
        ),
    }
    return {
        layout: {"mass_inventory": dict(inventory)}
        for layout in ("737", "transition_50pct", "BWB")
    }


def test_acceptance_mass_gate_uses_comparable_oew_mass_cg_and_physical_inertia():
    from scripts.build_acceptance_report import _mass_inventory_passed

    assert _mass_inventory_passed(_acceptance_mass_inventory_report())
    assert not _mass_inventory_passed(
        _acceptance_mass_inventory_report(mass_delta=2.0e-6)
    )
    assert not _mass_inventory_passed(
        _acceptance_mass_inventory_report(cg_error=2.0e-6)
    )
    assert not _mass_inventory_passed(
        _acceptance_mass_inventory_report(
            inertia_tensor=[
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -0.5],
            ]
        )
    )
