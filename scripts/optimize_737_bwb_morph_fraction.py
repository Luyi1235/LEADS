"""Optimize the 737-to-BWB layout morph fraction with native RCAIDE VLM.

This is a proof-of-concept scalar optimization of CL/CDi at one fixed
untrimmed subsonic flight condition. It is not a whole-aircraft or Mission
optimization.
"""

from __future__ import annotations

from dataclasses import asdict
import importlib
import json
from dataclasses import asdict
import sys
from pathlib import Path

import numpy as np


def _load_vehicle(module_name: str):
    return importlib.import_module(module_name).vehicle_setup()


def _cg(vehicle):
    value = np.asarray(vehicle.mass_properties.center_of_gravity, dtype=float)
    if value.size < 3:
        raise ValueError("Vehicle center_of_gravity must contain XYZ coordinates.")
    result = value.reshape(-1, 3)[0]
    if not np.all(np.isfinite(result)):
        raise ValueError("Vehicle center_of_gravity must be finite.")
    return result


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    upstream = root / "upstream" / "RCAIDE_LEADS"
    if not (upstream / "RCAIDE").is_dir():
        raise SystemExit(
            "RCAIDE submodule is missing. Run "
            "'git submodule update --init --recursive' from the repository root."
        )
    sys.path.insert(0, str(upstream))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from RCAIDE.Library.Methods.Geometry.Planform.wing_planform import wing_planform
    from cross_layout_morphing.optimization import (
        VLMFlightCondition,
        maximize_morph_lift_to_induced_drag,
    )
    from cross_layout_morphing.reference_cases import (
        build_737_bwb_patch_seams,
        build_737_bwb_reference_pair,
    )

    vehicle_737 = _load_vehicle("VnV.Vehicles.Boeing_737")
    vehicle_bwb = _load_vehicle("VnV.Vehicles.BWB")
    for vehicle in (vehicle_737, vehicle_bwb):
        for wing in vehicle.wings:
            wing_planform(wing)

    aircraft_737, aircraft_bwb, metadata = build_737_bwb_reference_pair(
        vehicle_737, vehicle_bwb
    )
    seams = build_737_bwb_patch_seams(
        aircraft_737, aircraft_bwb, alpha=0.5
    )
    flight_condition = VLMFlightCondition(
        angle_of_attack_deg=3.0,
        mach=0.30,
        speed_of_sound_m_s=340.0,
    )

    results = {}
    for variant in ("linear", "c1_constrained"):
        result = maximize_morph_lift_to_induced_drag(
            aircraft_737,
            aircraft_bwb,
            cg_a=_cg(vehicle_737),
            cg_b=_cg(vehicle_bwb),
            flight_condition=flight_condition,
            variant=variant,
            seams=seams,
            initial_alpha=0.5,
            max_iterations=40,
        )
        if not result["success"]:
            raise RuntimeError(
                f"{variant} morph optimization did not converge: {result['message']}"
            )
        results[variant] = result

    print(json.dumps({
        "optimizer": "SciPy L-BFGS-B with JAX value_and_grad and pinned RCAIDE VLM",
        "design_variable": "layout morph fraction alpha in [0, 1]",
        "objective": "maximize CLift / CDrag_induced",
        "flight_condition": {
            "angle_of_attack_deg": flight_condition.angle_of_attack_deg,
            "mach": flight_condition.mach,
            "speed_of_sound_m_s": flight_condition.speed_of_sound_m_s,
            "velocity_m_s": flight_condition.mach * flight_condition.speed_of_sound_m_s,
        },
        "reference_pair": asdict(metadata),
        "results": results,
        "interpretation": (
            "This demonstrates a working gradient-driven optimization loop "
            "over one cross-layout morph variable for the four-patch camber "
            "surface model. The objective uses induced drag only and fixed "
            "angle of attack; it is not a trimmed whole-aircraft or mission "
            "performance optimum."
        ),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
