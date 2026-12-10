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
