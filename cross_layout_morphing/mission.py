"""Host-side bridge for validating cross-layout candidates with RCAIDE Mission.

The current morph representation is a VLM camber-sheet model, not a complete
RCAIDE vehicle OML. This adapter therefore accepts explicit vehicle, analysis
and mission factories instead of pretending that sectioned VLM points can be
assigned directly to a flight-ready vehicle. A caller must provide a builder
that updates planform/section geometry, mass properties, propulsion and control
metadata consistently before the native sequential mission is evaluated.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np


VehicleBuilder = Callable[[np.ndarray], Any]
AnalysesBuilder = Callable[[Any, np.ndarray], Any]
MissionBuilder = Callable[[Any, Any, np.ndarray], Any]
MissionMetricExtractor = Callable[[Any, Any, np.ndarray], Mapping[str, Any]]
MissionConvergenceChecker = Callable[[Any], bool]
MissionFailureMetricProvider = Callable[[Any, Any, np.ndarray], Mapping[str, Any]]
MissionInitializer = Callable[[Any, Any, np.ndarray], Any]


@dataclass(frozen=True)
class MissionEvaluation:
    """Scalar mission metrics plus the native RCAIDE result object."""

    design: np.ndarray
    metrics: Mapping[str, float]
    converged: bool | None
    mission_result: Any

    def __post_init__(self) -> None:
        design = np.array(self.design, dtype=float, copy=True)
        if design.ndim != 1 or not np.all(np.isfinite(design)):
            raise ValueError("MissionEvaluation.design must be a finite vector.")
        design.setflags(write=False)
        metrics = {str(key): float(value) for key, value in self.metrics.items()}
        if not metrics or any(not key for key in metrics):
            raise ValueError("MissionEvaluation.metrics must contain named scalar values.")
        if not all(np.isfinite(value) for value in metrics.values()):
            raise ValueError("MissionEvaluation.metrics must contain only finite values.")
        if self.converged is not None and not isinstance(self.converged, (bool, np.bool_)):
            raise TypeError("MissionEvaluation.converged must be bool or None.")
        object.__setattr__(self, "design", design)
        object.__setattr__(self, "metrics", MappingProxyType(metrics))
        if self.converged is not None:
            object.__setattr__(self, "converged", bool(self.converged))


class RCAIDEMissionEvaluator:
    """Build and run one fresh RCAIDE sequential mission for each design.

    The evaluator deliberately stays outside JAX tracing. RCAIDE mission
    segments solve their own coupled state/propulsion residuals and may use
    host-side setup. Use this adapter for independent mission validation or
    derivative-free outer loops until a full-vehicle differentiable mission
    bridge is available.

    Factories receive a copied NumPy design vector. The mission factory must
    return one Sequential_Segments mission (not the Missions container) with
    its segment analyses already attached, following RCAIDE's native pattern.
    """

    def __init__(
        self,
        *,
        vehicle_builder: VehicleBuilder,
        analyses_builder: AnalysesBuilder,
        mission_builder: MissionBuilder,
        metrics_extractor: MissionMetricExtractor,
        convergence_checker: MissionConvergenceChecker | None = None,
        failure_metrics: MissionFailureMetricProvider | None = None,
        mission_initializer: MissionInitializer | None = None,
    ) -> None:
        callbacks = {
            "vehicle_builder": vehicle_builder,
            "analyses_builder": analyses_builder,
            "mission_builder": mission_builder,
            "metrics_extractor": metrics_extractor,
        }
        for name, callback in callbacks.items():
            if not callable(callback):
                raise TypeError(f"{name} must be callable.")
        if convergence_checker is not None and not callable(convergence_checker):
            raise TypeError("convergence_checker must be callable or None.")
        if failure_metrics is not None and not callable(failure_metrics):
            raise TypeError("failure_metrics must be callable or None.")
        if mission_initializer is not None and not callable(mission_initializer):
            raise TypeError("mission_initializer must be callable or None.")
        self.vehicle_builder = vehicle_builder
        self.analyses_builder = analyses_builder
        self.mission_builder = mission_builder
        self.metrics_extractor = metrics_extractor
        self.convergence_checker = convergence_checker
        self.failure_metrics = failure_metrics
        self.mission_initializer = mission_initializer

    @staticmethod
    def _design_vector(design: Any) -> np.ndarray:
        values = np.asarray(design, dtype=float)
        if values.ndim != 1 or values.size < 1 or not np.all(np.isfinite(values)):
            raise ValueError("design must be a non-empty finite one-dimensional vector.")
        return np.array(values, dtype=float, copy=True)

    @staticmethod
    def _scalar_metrics(values: Mapping[str, Any]) -> dict[str, float]:
        if not isinstance(values, Mapping) or not values:
            raise ValueError("metrics_extractor must return a non-empty mapping.")
        metrics: dict[str, float] = {}
        for key, value in values.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("Mission metric names must be non-empty strings.")
            scalar = np.asarray(value, dtype=float)
            if scalar.shape != ():
                raise ValueError(
                    f"Mission metric {key!r} must be a scalar; received shape {scalar.shape}."
                )
            number = float(scalar)
            if not np.isfinite(number):
                raise ValueError(f"Mission metric {key!r} must be finite.")
            metrics[key] = number
        return metrics

    def evaluate(self, design: Any) -> MissionEvaluation:
        """Build vehicle/analyses/mission, execute it, and extract scalar outputs."""
        vector = self._design_vector(design)
        vehicle = self.vehicle_builder(np.array(vector, copy=True))
        if vehicle is None:
            raise RuntimeError("vehicle_builder returned None.")
        analyses = self.analyses_builder(vehicle, np.array(vector, copy=True))
        if analyses is None:
            raise RuntimeError("analyses_builder returned None.")
        mission = self.mission_builder(
            vehicle, analyses, np.array(vector, copy=True)
        )
        evaluate = getattr(mission, "evaluate", None)
        if not callable(evaluate):
            raise TypeError(
                "mission_builder must return one RCAIDE Sequential_Segments-like object "
                "with evaluate()."
            )
        try:
            if self.mission_initializer is not None:
                self.mission_initializer(
                    mission, vehicle, np.array(vector, copy=True)
                )
            mission_result = evaluate()
            if mission_result is None:
                mission_result = mission
            converged = (
                None
                if self.convergence_checker is None
                else bool(self.convergence_checker(mission_result))
            )
        except Exception:
            if self.failure_metrics is None:
                raise
            mission_result = mission
            converged = False

        if converged is False:
            if self.failure_metrics is None:
                raise RuntimeError(
                    "RCAIDE mission did not converge. Supply failure_metrics to "
                    "return finite constraint-violating outputs to a joint optimizer."
                )
            raw_metrics = self.failure_metrics(
                mission_result, vehicle, np.array(vector, copy=True)
            )
        else:
            raw_metrics = self.metrics_extractor(
                mission_result, vehicle, np.array(vector, copy=True)
            )
        metrics = self._scalar_metrics(raw_metrics)
        return MissionEvaluation(
            design=vector,
            metrics=metrics,
            converged=converged,
            mission_result=mission_result,
        )

    def evaluate_many(self, designs: Sequence[Any]) -> tuple[MissionEvaluation, ...]:
        """Evaluate candidates sequentially, creating a fresh mission per design."""
        if isinstance(designs, (str, bytes)) or not isinstance(designs, Sequence):
            raise TypeError("designs must be a sequence of design vectors.")
        if not designs:
            raise ValueError("designs must contain at least one candidate.")
        return tuple(self.evaluate(design) for design in designs)


__all__ = [
    "MissionEvaluation",
    "RCAIDEMissionEvaluator",
]
