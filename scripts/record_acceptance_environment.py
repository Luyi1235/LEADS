#!/usr/bin/env python
"""Record and verify the pinned LEADS/RCAIDE/RCAIDE_GUI acceptance environment."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RCAIDE_COMMIT = "32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469"
RCAIDE_GUI_COMMIT = "56429200e1e1a2ab0456521405e744c9e8058007"


def _revision(path: Path, label: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Could not identify {label} checkout at {path}: {error}") from error


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gui-root",
        type=Path,
        default=ROOT.parent / "RCAIDE_GUI",
        help="Pinned RCAIDE_GUI source checkout.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "validation-results" / "environment.json",
    )
    parser.add_argument(
        "--pip-freeze-output",
        type=Path,
        default=ROOT / "validation-results" / "environment" / "pip-freeze.txt",
    )
    args = parser.parse_args()

    leads_commit = _revision(ROOT, "LEADS")
    rcaide_commit = _revision(ROOT / "upstream" / "RCAIDE_LEADS", "pinned RCAIDE")
    gui_commit = _revision(args.gui_root.resolve(), "RCAIDE_GUI")
    if rcaide_commit != RCAIDE_COMMIT:
        raise SystemExit(
            f"RCAIDE revision mismatch: expected {RCAIDE_COMMIT}, got {rcaide_commit}."
        )
    if gui_commit != RCAIDE_GUI_COMMIT:
        raise SystemExit(
            f"RCAIDE_GUI revision mismatch: expected {RCAIDE_GUI_COMMIT}, got {gui_commit}."
        )

    try:
        freeze = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Could not record pip freeze: {error}") from error

    report = {
        "leads_commit": leads_commit,
        "rcaide_commit": rcaide_commit,
        "rcaide_gui_commit": gui_commit,
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "pip_freeze_file": str(args.pip_freeze_output),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.pip_freeze_output.parent.mkdir(parents=True, exist_ok=True)
    args.pip_freeze_output.write_text(freeze, encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
