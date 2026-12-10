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

def test_gui_compatibility_patch_omits_unsupported_hybrid_without_aliasing(tmp_path):
    from scripts.export_acceptance_gui_cases import _patch_gui_for_pinned_rcaide

    widget = tmp_path / "tabs" / "analysis" / "widgets" / "weights_widget.py"
    widget.parent.mkdir(parents=True)
    widget.write_text(
        '    _CLASS_MAP = {\\n'
        '        "Conventional Transport": RCAIDE.Framework.Analyses.Weights.Conventional_Transport,\\n'
        '        "Hybrid":                        RCAIDE.Framework.Analyses.Weights.Hybrid,\\n'
        '    }\\n',
        encoding="utf-8",
    )

    status = _patch_gui_for_pinned_rcaide(tmp_path)
    patched = widget.read_text(encoding="utf-8")

    assert status == "omitted_unsupported_hybrid_weights_option"
    assert "RCAIDE.Framework.Analyses.Weights.Hybrid" not in patched
    assert "LEADS acceptance compatibility" in patched
    assert _patch_gui_for_pinned_rcaide(tmp_path) == status

