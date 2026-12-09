"""Unified geometry, mass/CG, control and mission design optimization.

The evaluator is model-agnostic: an RCAIDEMissionEvaluator (or another object
exposing evaluate(vector)) performs the complete vehicle, trim-constrained
mission and metric extraction for each candidate. Mission outputs such as
lift residual, pitching-moment coefficient, static margin, control deflection,
takeoff mass, CG and fuel burn enter one optimizer.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import numpy as np


DesignCategory = Literal["geometry", "weight", "cg", "control", "mission"]
_ALLOWED_CATEGORIES = {"geometry", "weight", "cg", "control", "mission"}


@dataclass(frozen=True)
class DesignVariable:
    """One scaled scalar in the unified cross-layout design vector."""

    name: str
    category: DesignCategory
    initial: float
    lower: float
    upper: float
    scale: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("DesignVariable.name must be a non-empty string.")
        if self.category not in _ALLOWED_CATEGORIES:
            raise ValueError(
                f"DesignVariable.category must be one of {sorted(_ALLOWED_CATEGORIES)}."
            )
        values = np.asarray(
            [self.initial, self.lower, self.upper, self.scale], dtype=float
        )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Design variable {self.name!r} must be finite.")
        if self.lower >= self.upper:
            raise ValueError(f"Design variable {self.name!r} must satisfy lower < upper.")
        if not self.lower <= self.initial <= self.upper:
            raise ValueError(f"Design variable {self.name!r} initial value is outside bounds.")
        if self.scale <= 0.0:
            raise ValueError(f"Design variable {self.name!r} scale must be positive.")


@dataclass(frozen=True)
class OutputConstraint:
    """A mission-output constraint; inequalities use the stated physical sense."""

    name: str
    sense: Literal[">", "<", "="]
    bound: float
    scale: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("OutputConstraint.name must be a non-empty string.")
        if self.sense not in (">", "<", "="):
            raise ValueError("OutputConstraint.sense must be '>', '<' or '='.")
        if not np.isfinite(self.bound):
            raise ValueError(f"Constraint {self.name!r} bound must be finite.")
        if not np.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError(f"Constraint {self.name!r} scale must be finite and positive.")


@dataclass(frozen=True)
class JointDesignEvaluation:
    """Immutable record of one complete vehicle/mission evaluation."""

    vector: np.ndarray
    design: Mapping[str, float]
    outputs: Mapping[str, float]
    mission_converged: bool | None

    def __post_init__(self) -> None:
        vector = np.array(self.vector, dtype=float, copy=True)
        if vector.ndim != 1 or not np.all(np.isfinite(vector)):
            raise ValueError("JointDesignEvaluation.vector must be a finite vector.")
        vector.setflags(write=False)
        outputs = {str(key): float(value) for key, value in self.outputs.items()}
        if not outputs or any(not key for key in outputs):
            raise ValueError("Joint-design outputs must be a non-empty named mapping.")
        if not all(np.isfinite(value) for value in outputs.values()):
            raise ValueError("Joint-design outputs must all be finite scalars.")
        if self.mission_converged is not None and not isinstance(
            self.mission_converged, (bool, np.bool_)
        ):
            raise TypeError("mission_converged must be bool or None.")
        object.__setattr__(self, "vector", vector)
        object.__setattr__(self, "design", MappingProxyType(dict(self.design)))
        object.__setattr__(self, "outputs", MappingProxyType(outputs))
        if self.mission_converged is not None:
            object.__setattr__(self, "mission_converged", bool(self.mission_converged))


@dataclass(frozen=True)
class JointDesignResult:
    """Host-side summary of the unified optimization."""

    design: Mapping[str, float]
    outputs: Mapping[str, float]
    constraint_residuals: Mapping[str, float]
    objective: float
    success: bool
    message: str
    iterations: int
    history: tuple[JointDesignEvaluation, ...]
    optimizer_result: Any

    def __post_init__(self) -> None:
        object.__setattr__(self, "design", MappingProxyType(dict(self.design)))
        object.__setattr__(self, "outputs", MappingProxyType(dict(self.outputs)))
        object.__setattr__(
            self, "constraint_residuals", MappingProxyType(dict(self.constraint_residuals))
        )


class JointDesignProblem:
    """Optimize one complete RCAIDE mission with aero-trim/stability constraints.

    mission_evaluator.evaluate(vector) must build a fresh vehicle, apply
    geometry/mass/CG/control variables, build native RCAIDE analyses and a
    mission, solve it, and return an object with metrics and optional
    converged fields (RCAIDEMissionEvaluator returns MissionEvaluation).

    A typical constraint set is:
      * lift_trim_residual = 0 (the mission force-z residual);
      * pitch_moment_coefficient = 0 (the outer trim equality);
      * static_margin_min >= 0.05;
      * elevator_deflection_max <= the physical hinge limit;
      * takeoff_mass <= MTOW and fuel_margin >= the required reserve.

    The elevator command is an outer design variable. The cruise mission
    solves axial and vertical force equilibrium using throttle and pitch angle;
    the remaining pitching-moment coefficient is an equality constraint.
    This makes trim part of the optimization problem rather than a separate
    post-hoc validation.

    SLSQP uses bounded finite differences around the full mission evaluator.
    This is intentionally conservative and can be expensive. The cache ensures
    objective and constraint requests at the same candidate share one mission
    evaluation. A differentiable RCAIDE Design_Problem path can replace this
    finite-difference driver once all geometry/mass updates are differentiable.
    """

    def __init__(
        self,
        mission_evaluator: Any,
        variables: Sequence[DesignVariable],
        *,
        objective: str = "fuel_burn",
        objective_scale: float = 1.0,
        objective_sense: Literal["minimize", "maximize"] = "minimize",
        constraints: Sequence[OutputConstraint] = (),
        require_mission_convergence: bool = True,
        mission_failure_penalty: float = 1.0e4,
        cache_size: int = 256,
    ) -> None:
        if not callable(getattr(mission_evaluator, "evaluate", None)):
            raise TypeError("mission_evaluator must provide evaluate(design_vector).")
        if isinstance(variables, (str, bytes)) or not isinstance(variables, Sequence) or not variables:
            raise ValueError("variables must be a non-empty sequence of DesignVariable objects.")
        variable_list = tuple(variables)
        if any(not isinstance(item, DesignVariable) for item in variable_list):
            raise TypeError("Every variable must be a DesignVariable.")
        names = [item.name for item in variable_list]
        if len(set(names)) != len(names):
            raise ValueError("Design variable names must be unique.")
        if not isinstance(constraints, Sequence):
            raise TypeError("constraints must be a sequence of OutputConstraint objects.")
        constraint_list = tuple(constraints)
        if any(not isinstance(item, OutputConstraint) for item in constraint_list):
            raise TypeError("Every constraint must be an OutputConstraint.")
        constraint_names = [item.name for item in constraint_list]
        if len(set(constraint_names)) != len(constraint_names):
            raise ValueError("Constraint output names must be unique.")
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError("objective must be a non-empty output name.")
        if not np.isfinite(objective_scale) or objective_scale <= 0.0:
            raise ValueError("objective_scale must be finite and positive.")
        if objective_sense not in ("minimize", "maximize"):
            raise ValueError("objective_sense must be 'minimize' or 'maximize'.")
        if not isinstance(require_mission_convergence, bool):
            raise TypeError("require_mission_convergence must be boolean.")
        if not np.isfinite(mission_failure_penalty) or mission_failure_penalty <= 0.0:
            raise ValueError("mission_failure_penalty must be finite and positive.")
        if isinstance(cache_size, bool) or int(cache_size) != cache_size or cache_size < 1:
            raise ValueError("cache_size must be a positive integer.")

        self.mission_evaluator = mission_evaluator
        self.variables = variable_list
        self.objective_name = objective
        self.objective_scale = float(objective_scale)
        self.objective_sense = objective_sense
        self.constraints = constraint_list
        self.require_mission_convergence = require_mission_convergence
        self.mission_failure_penalty = float(mission_failure_penalty)
        self.cache_size = int(cache_size)
        self._cache: dict[bytes, JointDesignEvaluation] = {}
        self._history: list[JointDesignEvaluation] = []

    @property
    def design_size(self) -> int:
        return len(self.variables)

    @property
    def initial_design(self) -> np.ndarray:
        return np.asarray([item.initial for item in self.variables], dtype=float)

    @property
    def lower_bounds(self) -> np.ndarray:
        return np.asarray([item.lower for item in self.variables], dtype=float)

    @property
    def upper_bounds(self) -> np.ndarray:
        return np.asarray([item.upper for item in self.variables], dtype=float)

    @property
    def scales(self) -> np.ndarray:
        return np.asarray([item.scale for item in self.variables], dtype=float)

    @property
    def category_indices(self) -> Mapping[str, tuple[int, ...]]:
        return MappingProxyType({
            category: tuple(
                index for index, variable in enumerate(self.variables)
                if variable.category == category
            )
            for category in sorted(_ALLOWED_CATEGORIES)
        })

    def design_mapping(self, vector: Any) -> dict[str, float]:
        values = np.asarray(vector, dtype=float)
        if values.shape != (self.design_size,) or not np.all(np.isfinite(values)):
            raise ValueError(f"design vector must be finite with shape ({self.design_size},).")
        if np.any(values < self.lower_bounds - 1.0e-10) or np.any(
            values > self.upper_bounds + 1.0e-10
        ):
            raise ValueError("design vector lies outside the declared bounds.")
        return {
            variable.name: float(value)
            for variable, value in zip(self.variables, values)
        }

    def evaluate(self, vector: Any) -> JointDesignEvaluation:
        values = np.asarray(vector, dtype=float)
        design = self.design_mapping(values)
        key = np.asarray(values, dtype=np.float64).tobytes()
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        mission_evaluation = self.mission_evaluator.evaluate(
            np.array(values, dtype=float, copy=True)
        )
        raw_outputs = getattr(mission_evaluation, "metrics", None)
        if not isinstance(raw_outputs, Mapping) or not raw_outputs:
            raise TypeError("mission_evaluator result must expose a non-empty metrics mapping.")
        outputs: dict[str, float] = {}
        for name, value in raw_outputs.items():
            scalar = np.asarray(value, dtype=float)
            if scalar.shape != ():
                raise ValueError(f"Mission output {name!r} must be scalar.")
            number = float(scalar)
            if not np.isfinite(number):
                raise ValueError(f"Mission output {name!r} must be finite.")
            outputs[str(name)] = number
        required = [self.objective_name] + [item.name for item in self.constraints]
        missing = [name for name in required if name not in outputs]
        if missing:
            raise KeyError(f"Mission evaluator omitted required outputs: {missing}.")
        converged = getattr(mission_evaluation, "converged", None)
        evaluation = JointDesignEvaluation(
            vector=values,
            design=design,
            outputs=outputs,
            mission_converged=converged,
        )
        self._cache[key] = evaluation
        self._history.append(evaluation)
        if len(self._cache) > self.cache_size:
            oldest = next(iter(self._cache))
            del self._cache[oldest]
        return evaluation

    @staticmethod
    def _constraint_residual(value: float, constraint: OutputConstraint) -> float:
        if constraint.sense == ">":
            return (value - constraint.bound) / constraint.scale
        if constraint.sense == "<":
            return (constraint.bound - value) / constraint.scale
        return (value - constraint.bound) / constraint.scale

    def constraint_residuals(
        self, evaluation: JointDesignEvaluation
    ) -> dict[str, float]:
        return {
            constraint.name: self._constraint_residual(
                evaluation.outputs[constraint.name], constraint
            )
            for constraint in self.constraints
        }

    def is_feasible(
        self,
        evaluation: JointDesignEvaluation,
        *,
        tolerance: float = 1.0e-5,
    ) -> bool:
        if self.require_mission_convergence and evaluation.mission_converged is False:
            return False
        for constraint in self.constraints:
            residual = self._constraint_residual(
                evaluation.outputs[constraint.name], constraint
            )
            if constraint.sense == "=":
                if abs(residual) > tolerance:
                    return False
            elif residual < -tolerance:
                return False
        return True

    def optimize(
        self,
        *,
        initial_design: Any = None,
        method: str = "SLSQP",
        max_iterations: int = 40,
        tolerance: float = 1.0e-5,
        finite_difference_step: float | None = None,
        display: bool = False,
    ) -> JointDesignResult:
        """Run the unified optimizer using scaled bounded design variables."""
        try:
            from scipy.optimize import minimize
        except ImportError as error:
            raise ImportError("JointDesignProblem.optimize requires scipy.") from error
        if isinstance(max_iterations, bool) or int(max_iterations) != max_iterations or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer.")
        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("tolerance must be finite and positive.")
        if finite_difference_step is not None and (
            not np.isfinite(finite_difference_step) or finite_difference_step <= 0.0
        ):
            raise ValueError("finite_difference_step must be finite and positive or None.")

        equality_count = sum(item.sense == "=" for item in self.constraints)
        if equality_count > self.design_size:
            raise ValueError(
                "SLSQP cannot satisfy more independent equality constraints than "
                "there are design variables; add variables or reduce the equality set."
            )

        start = self.initial_design if initial_design is None else np.asarray(initial_design, dtype=float)
        self.design_mapping(start)
        scales = self.scales
        x0 = start / scales
        bounds = list(zip(self.lower_bounds / scales, self.upper_bounds / scales))
        objective_sign = 1.0 if self.objective_sense == "minimize" else -1.0

        def evaluate_scaled(x: Any) -> JointDesignEvaluation:
            return self.evaluate(np.asarray(x, dtype=float) * scales)

        def objective(x: Any) -> float:
            evaluation = evaluate_scaled(x)
            value = evaluation.outputs[self.objective_name]
            if self.require_mission_convergence and evaluation.mission_converged is False:
                if self.objective_sense == "minimize":
                    value += self.mission_failure_penalty
                else:
                    value -= self.mission_failure_penalty
            return objective_sign * value / self.objective_scale

        scipy_constraints = []
        for constraint in self.constraints:
            if constraint.sense == "=":
                scipy_constraints.append({
                    "type": "eq",
                    "fun": lambda x, c=constraint: self._constraint_residual(
                        evaluate_scaled(x).outputs[c.name], c
                    ),
                })
            else:
                scipy_constraints.append({
                    "type": "ineq",
                    "fun": lambda x, c=constraint: self._constraint_residual(
                        evaluate_scaled(x).outputs[c.name], c
                    ),
                })

        if self.require_mission_convergence:
            scipy_constraints.append({
                "type": "ineq",
                "fun": lambda x: (
                    -1.0
                    if evaluate_scaled(x).mission_converged is False
                    else 1.0
                ),
            })

        options = {"maxiter": int(max_iterations), "ftol": float(tolerance), "disp": bool(display)}
        if finite_difference_step is not None:
            options["eps"] = float(finite_difference_step)
        result = minimize(
            objective,
            x0,
            method=method,
            bounds=bounds,
            constraints=scipy_constraints,
            options=options,
            tol=tolerance,
        )
        final = evaluate_scaled(result.x)
        return JointDesignResult(
            design=final.design,
            outputs=final.outputs,
            constraint_residuals=self.constraint_residuals(final),
            objective=float(final.outputs[self.objective_name]),
            success=bool(result.success and self.is_feasible(final, tolerance=tolerance)),
            message=str(result.message),
            iterations=int(getattr(result, "nit", 0)),
            history=tuple(self._history),
            optimizer_result=result,
        )

    def clear_cache(self) -> None:
        """Discard cached mission results before a changed model/fidelity is used."""
        self._cache.clear()
        self._history.clear()


__all__ = [
    "DesignVariable",
    "OutputConstraint",
    "JointDesignEvaluation",
    "JointDesignResult",
    "JointDesignProblem",
]
