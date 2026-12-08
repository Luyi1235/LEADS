import numpy as np
import pytest

from cross_layout_morphing.mission import RCAIDEMissionEvaluator


class FakeMission:
    def __init__(self, vehicle, analyses, design):
        self.vehicle = vehicle
        self.analyses = analyses
        self.design = np.array(design, copy=True)
        self.evaluated = False
        self.converged = True

    def evaluate(self):
        self.evaluated = True
        self.results = {
            "fuel_burn": 1200.0 + 100.0 * self.design[0],
            "range": 1800.0 - 50.0 * self.design[0],
        }
        return self


def make_evaluator():
    return RCAIDEMissionEvaluator(
        vehicle_builder=lambda design: {"layout": float(design[0])},
        analyses_builder=lambda vehicle, design: {"vehicle": vehicle, "mesh_level": len(design)},
        mission_builder=lambda vehicle, analyses, design: FakeMission(vehicle, analyses, design),
        metrics_extractor=lambda result, vehicle, design: {
            "fuel_burn": result.results["fuel_burn"],
            "range": result.results["range"],
            "layout_fraction": design[0],
        },
        convergence_checker=lambda result: result.converged,
    )


def test_mission_evaluator_builds_fresh_vehicle_analysis_and_mission():
    evaluator = make_evaluator()
    first = evaluator.evaluate(np.asarray([0.2, 0.01]))
    second = evaluator.evaluate(np.asarray([0.8, -0.02]))

    assert first.converged is True
    assert second.converged is True
    assert first.metrics["fuel_burn"] == pytest.approx(1220.0)
    assert second.metrics["range"] == pytest.approx(1760.0)
    assert first.mission_result is not second.mission_result
    assert first.mission_result.evaluated
    assert first.design.flags.writeable is False


def test_mission_evaluator_supports_multiple_candidates_in_order():
    results = make_evaluator().evaluate_many(([0.0], [0.5], [1.0]))
    assert [item.metrics["layout_fraction"] for item in results] == [0.0, 0.5, 1.0]


@pytest.mark.parametrize("metrics,match", [
    ({"fuel_burn": np.asarray([1.0, 2.0])}, "must be a scalar"),
    ({"fuel_burn": np.nan}, "must be finite"),
    ({}, "non-empty mapping"),
])
def test_mission_evaluator_rejects_invalid_metric_outputs(metrics, match):
    evaluator = RCAIDEMissionEvaluator(
        vehicle_builder=lambda design: object(),
        analyses_builder=lambda vehicle, design: object(),
        mission_builder=lambda vehicle, analyses, design: FakeMission(vehicle, analyses, design),
        metrics_extractor=lambda result, vehicle, design: metrics,
    )
    with pytest.raises(ValueError, match=match):
        evaluator.evaluate([0.4])


def test_mission_evaluator_rejects_non_mission_builder_result():
    evaluator = RCAIDEMissionEvaluator(
        vehicle_builder=lambda design: object(),
        analyses_builder=lambda vehicle, design: object(),
        mission_builder=lambda vehicle, analyses, design: object(),
        metrics_extractor=lambda result, vehicle, design: {"fuel_burn": 1.0},
    )
    with pytest.raises(TypeError, match="Sequential_Segments-like"):
        evaluator.evaluate([0.4])


def test_mission_evaluator_validates_design_vector_and_factories():
    with pytest.raises(ValueError, match="non-empty finite"):
        make_evaluator().evaluate([np.nan])
    with pytest.raises(TypeError, match="vehicle_builder"):
        RCAIDEMissionEvaluator(
            vehicle_builder=None,
            analyses_builder=lambda vehicle, design: object(),
            mission_builder=lambda vehicle, analyses, design: object(),
            metrics_extractor=lambda result, vehicle, design: {"fuel_burn": 1.0},
        )
