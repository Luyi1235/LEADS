"""Check whole-vehicle topology inventory and exact native endpoint recovery."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "upstream" / "RCAIDE_LEADS")]
    from RCAIDE.Library.Methods.Geometry.Planform.wing_planform import wing_planform
    from cross_layout_morphing.adapters import (
        rcaide_vehicle_vlm_patch_order, sectioned_aircraft_to_vlm_distribution,
    )
    from cross_layout_morphing.reference_cases.whole_vehicle_transition import (
        build_737_bwb_whole_vehicle_transition,
    )
    from cross_layout_morphing.geometry.sections import SectionedSurface
    from cross_layout_morphing.geometry.quality import surface_quality_metrics

    vehicles = [importlib.import_module("VnV.Vehicles." + tag).vehicle_setup()
                for tag in ("Boeing_737", "BWB")]
    for v in vehicles:
        for wing in v.wings:
            wing_planform(wing)
    pair = build_737_bwb_whole_vehicle_transition(*vehicles)
    report = {"canonical_patches": list(pair.source.patch_ids), "endpoints": {}, "samples": []}
    for layout, vehicle, original, count in (
        ("737", vehicles[0], pair.native_source, 1344),
        ("BWB", vehicles[1], pair.native_target, 768),
    ):
        order = rcaide_vehicle_vlm_patch_order(vehicle)
        recovered = pair.native_endpoint(layout)
        baseline = sectioned_aircraft_to_vlm_distribution(original, patch_order=order)
        candidate = sectioned_aircraft_to_vlm_distribution(recovered, patch_order=order)
        assert baseline.n_cp == candidate.n_cp == count
        assert set(candidate) == set(baseline)
        for field in baseline:
            if field == "patch_ids":
                assert candidate[field] == baseline[field]
                continue
            np.testing.assert_allclose(candidate[field], baseline[field], rtol=1e-9, atol=1e-9,
                                       err_msg=field)
        report["endpoints"][layout] = {
            "panels": count, "patches": len(order), "lattice_fields_match": True,
        }

    for alpha in np.linspace(0., 1., 5):
        state = pair.evaluate(alpha)
        quality = {}
        for key, points in state.points.items():
            surface = pair.source.patches[key].surface
            metrics = surface_quality_metrics(SectionedSurface(
                surface.span_eta, surface.curve_eta, points))
            assert metrics.is_valid, f"degenerate patch {key} at {alpha}"
            quality[key] = metrics.minimum_panel_area
        report["samples"].append({
            "alpha": float(alpha),
            "weights": {k: float(w) for k,w in state.activation_weights.items()},
            "minimum_panel_area_by_patch": quality,
        })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
