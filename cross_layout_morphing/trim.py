"""Implicitly differentiable Newton trim solver for small aircraft systems.

The residual callback returns force/moment balance equations for a vector of
trim controls such as angle of attack and elevator/elevon deflection. JAX's
custom_root differentiates the converged root implicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

TrimResidual = Callable[..., Any]


@dataclass(frozen=True)
class TrimResult:
    """Trim controls and convergence diagnostics; values remain JAX arrays."""

    controls: Any
    residual: Any
    residual_norm: Any
    converged: Any


def solve_trim(
    residual_function: TrimResidual,
    initial_controls: Any,
    *args: Any,
    max_iterations: int = 40,
    tolerance: float = 1.0e-9,
    damping: float = 1.0e-8,
    maximum_step_norm: float = 0.25,
) -> TrimResult:
    """Solve a square trim system and differentiate its converged controls.

    The callback signature is residual_function(controls, *args). It must
    return one residual per control variable. Additional arguments may be
    differentiable JAX values such as morph fraction, weight, or speed.

    This solver targets small, well-scaled trim systems. Scale force and moment
    residuals before calling it if their magnitudes differ substantially.
    """
    if not callable(residual_function):
        raise TypeError("residual_function must be callable.")
    if isinstance(max_iterations, bool) or int(max_iterations) != max_iterations:
        raise ValueError("max_iterations must be a positive integer.")
    if max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer.")
    for value, name in (
        (tolerance, "tolerance"),
        (damping, "damping"),
        (maximum_step_norm, "maximum_step_norm"),
    ):
        if value <= 0.0:
            raise ValueError(f"{name} must be positive.")

    try:
        import jax
        import jax.numpy as jnp
    except ImportError as error:
        raise ImportError(
            "solve_trim requires the optional JAX dependency. "
            "Install the project with its [jax] extra."
        ) from error

    initial = jnp.asarray(initial_controls)
    if initial.ndim != 1 or initial.shape[0] < 1:
        raise ValueError(
            "initial_controls must be a non-empty one-dimensional vector."
        )

    def residual(controls):
        value = jnp.asarray(residual_function(controls, *args))
        if value.shape != initial.shape:
            raise ValueError(
                "The trim residual must have the same shape as initial_controls."
            )
        return value

    def newton_solve(function, guess):
        def condition(state):
            iteration, controls = state
            norm = jnp.linalg.norm(function(controls), ord=jnp.inf)
            return jnp.logical_and(iteration < max_iterations, norm > tolerance)

        def body(state):
            iteration, controls = state
            value = function(controls)
            jacobian = jax.jacfwd(function)(controls)
            # Solve a damped least-squares system rather than the raw
            # Newton system. This remains well-defined when the trim Jacobian
            # is poorly conditioned near a control-authority boundary.
            normal_matrix = jacobian.T @ jacobian + damping * jnp.eye(
                controls.shape[0], dtype=controls.dtype
            )
            step = jnp.linalg.solve(normal_matrix, jacobian.T @ value)
            step_norm = jnp.linalg.norm(step)
            step = step * jnp.minimum(
                1.0,
                maximum_step_norm / jnp.maximum(step_norm, 1.0e-30),
            )

            # Backtracking prevents a locally valid Newton direction from
            # increasing the force/moment residual when the VLM response is
            # nonlinear. Keep the best trial and stop once it decreases the
            # squared residual norm.
            old_cost = jnp.vdot(value, value).real
            initial_line_state = (
                jnp.asarray(0),
                jnp.asarray(1.0, dtype=controls.dtype),
                controls,
                old_cost,
            )

            def line_condition(state):
                count, scale, candidate, cost = state
                del candidate
                return jnp.logical_and(
                    count < 16,
                    cost >= old_cost,
                )

            def line_body(state):
                count, scale, candidate, cost = state
                del candidate, cost
                trial = controls - scale * step
                trial_value = function(trial)
                trial_cost = jnp.vdot(trial_value, trial_value).real
                improved = trial_cost < old_cost
                return (
                    count + 1,
                    jnp.where(improved, scale, scale * 0.5),
                    jnp.where(improved, trial, controls),
                    jnp.where(improved, trial_cost, old_cost),
                )

            _, _, accepted_controls, _ = jax.lax.while_loop(
                line_condition,
                line_body,
                initial_line_state,
            )
            return iteration + 1, accepted_controls

        _, root = jax.lax.while_loop(
            condition,
            body,
            (jnp.asarray(0), guess),
        )
        return root

    def tangent_solve(linear_function, right_hand_side):
        basis = jnp.eye(initial.shape[0], dtype=right_hand_side.dtype)
        matrix = jax.vmap(linear_function)(basis).T
        return jnp.linalg.solve(matrix, right_hand_side)

    controls = jax.lax.custom_root(
        residual,
        initial,
        newton_solve,
        tangent_solve,
    )
    final_residual = residual(controls)
    residual_norm = jnp.linalg.norm(final_residual, ord=jnp.inf)
    return TrimResult(
        controls=controls,
        residual=final_residual,
        residual_norm=residual_norm,
        converged=jnp.logical_and(
            jnp.all(jnp.isfinite(controls)),
            jnp.logical_and(
                jnp.all(jnp.isfinite(final_residual)),
                residual_norm <= tolerance,
            ),
        ),
    )



@dataclass(frozen=True)
class NativeVLMTrimEvaluation:
    """Native VLM coefficients and scaled longitudinal trim residuals."""

    lift_coefficient: Any
    target_lift_coefficient: Any
    pitching_moment_coefficient: Any
    induced_drag_coefficient: Any
    residual: Any


@dataclass(frozen=True)
class NativeVLMTrimSolution:
    """Converged trim controls and the corresponding native VLM evaluation."""

    trim: TrimResult
    evaluation: NativeVLMTrimEvaluation


def estimate_neutral_point_x(
    center_of_gravity_x: float,
    reference_chord: float,
    lift_curve_slope: float,
    pitching_moment_slope: float,
) -> float:
    """Estimate the longitudinal neutral point from local VLM derivatives.

    Coordinates follow RCAIDE's body x-axis convention (positive aft). The
    derivatives are dCL/dalpha and dCM/dalpha about the supplied CG, evaluated
    at the same flight condition and configuration. This is a local linear
    estimate; it is not a substitute for a full stability envelope.
    """
    cg_x = float(center_of_gravity_x)
    chord = float(reference_chord)
    cl_alpha = float(lift_curve_slope)
    cm_alpha = float(pitching_moment_slope)
    if not np.all(np.isfinite([cg_x, chord, cl_alpha, cm_alpha])):
        raise ValueError("Neutral-point inputs must be finite.")
    if chord <= 0.0:
        raise ValueError("reference_chord must be positive.")
    if cl_alpha <= 0.0:
        raise ValueError("lift_curve_slope must be positive.")
    return float(cg_x - chord * cm_alpha / cl_alpha)


def center_of_gravity_x_for_static_margin(
    neutral_point_x: float,
    mean_aerodynamic_chord: float,
    static_margin_fraction: float,
) -> float:
    """Return the CG x-coordinate for a requested positive static margin.

    A positive static margin places the CG forward of the neutral point in
    RCAIDE's positive-aft x convention. This helper only computes a reference
    coordinate; it does not claim that the aircraft's mass distribution has
    been physically realized at that location.
    """
    neutral_x = float(neutral_point_x)
    mac = float(mean_aerodynamic_chord)
    margin = float(static_margin_fraction)
    if not np.all(np.isfinite([neutral_x, mac, margin])):
        raise ValueError("Static-margin inputs must be finite.")
    if mac <= 0.0:
        raise ValueError("mean_aerodynamic_chord must be positive.")
    if margin < 0.0 or margin >= 1.0:
        raise ValueError("static_margin_fraction must satisfy 0 <= margin < 1.")
    return float(neutral_x - margin * mac)


class NativeVLMTrimProblem:
    """Differentiable longitudinal trim coupled to native RCAIDE VLM.

    Shape mode zero is reserved for the longitudinal elevator/elevon command.
    Additional shape modes are independent outer-design parameters and are
    passed through design_parameters. The two implicit trim unknowns are
    flight angle of attack and the control-mode coefficient.

    Flight-alpha and control-mode bounds are enforced with a smooth tanh
    parameterization inside the implicit root solve. This prevents a nominally
    converged trim from relying on an actuator command outside its declared
    coefficient limits.
    """

    def __init__(
        self,
        morph_problem: Any,
        native_vlm_objective: Any,
        *,
        target_lift_coefficient: float | None = None,
        weight_provider: Callable[[Any, Any], Any] | None = None,
        dynamic_pressure: float | None = None,
        lift_residual_scale: float = 1.0,
        moment_residual_scale: float = 1.0,
        flight_alpha_bounds: tuple[float, float] | None = None,
        control_coefficient_bounds: tuple[float, float] | None = None,
    ) -> None:
        if not callable(getattr(morph_problem, "geometry_points", None)):
            raise TypeError("morph_problem must provide geometry_points().")
        n_modes = getattr(morph_problem, "n_modes", None)
        if isinstance(n_modes, bool) or not isinstance(n_modes, (int, np.integer)) or n_modes < 1:
            raise ValueError(
                "Longitudinal native VLM trim requires at least one shape mode; "
                "mode zero is the elevator/elevon control."
            )
        if getattr(morph_problem, "n_cases", 1) != 1:
            raise ValueError("Longitudinal native VLM trim currently supports one flight case.")
        if not callable(getattr(native_vlm_objective, "evaluate", None)):
            raise TypeError("native_vlm_objective must provide evaluate(distribution, design).")
        if (target_lift_coefficient is None) == (weight_provider is None):
            raise ValueError(
                "Specify exactly one of target_lift_coefficient or weight_provider."
            )
        if target_lift_coefficient is not None:
            target = float(target_lift_coefficient)
            if not np.isfinite(target) or target <= 0.0:
                raise ValueError("target_lift_coefficient must be finite and positive.")
            if dynamic_pressure is not None:
                raise ValueError("dynamic_pressure is only valid with weight_provider.")
            self.target_lift_coefficient = target
            self.weight_provider = None
            self.dynamic_pressure = None
        else:
            if not callable(weight_provider):
                raise TypeError("weight_provider must be callable.")
            pressure = float(dynamic_pressure)
            if not np.isfinite(pressure) or pressure <= 0.0:
                raise ValueError("dynamic_pressure must be finite and positive.")
            if not callable(getattr(native_vlm_objective, "_reference_geometry", None)):
                raise TypeError(
                    "Weight-based trim requires native_vlm_objective._reference_geometry()."
                )
            self.target_lift_coefficient = None
            self.weight_provider = weight_provider
            self.dynamic_pressure = pressure

        lift_scale = float(lift_residual_scale)
        moment_scale = float(moment_residual_scale)
        if not np.isfinite(lift_scale) or lift_scale <= 0.0:
            raise ValueError("lift_residual_scale must be finite and positive.")
        if not np.isfinite(moment_scale) or moment_scale <= 0.0:
            raise ValueError("moment_residual_scale must be finite and positive.")

        morph_flight_bounds = (
            getattr(morph_problem, "flight_alpha_bounds", None)
            if getattr(morph_problem, "has_flight_alpha", False)
            else None
        )
        if flight_alpha_bounds is None:
            alpha_bounds = morph_flight_bounds
        else:
            if not isinstance(flight_alpha_bounds, (tuple, list)) or len(flight_alpha_bounds) != 2:
                raise ValueError("flight_alpha_bounds must be a finite (lower, upper) pair in radians.")
            alpha_bounds = tuple(float(value) for value in flight_alpha_bounds)
            if (
                not np.all(np.isfinite(alpha_bounds))
                or alpha_bounds[0] >= alpha_bounds[1]
            ):
                raise ValueError("flight_alpha_bounds must be finite and satisfy lower < upper.")
            if morph_flight_bounds is not None and (
                alpha_bounds[0] < morph_flight_bounds[0]
                or alpha_bounds[1] > morph_flight_bounds[1]
            ):
                raise ValueError(
                    "flight_alpha_bounds must lie within the morph problem's flight-alpha bounds."
                )

        coefficient_start = int(morph_problem.shape_coefficient_start)
        morph_lower = np.asarray(morph_problem.lower_bounds, dtype=float)
        morph_upper = np.asarray(morph_problem.upper_bounds, dtype=float)
        if coefficient_start >= morph_lower.size:
            raise ValueError("The morph problem has no coefficient bound for its control mode.")
        morph_control_bounds = (
            float(morph_lower[coefficient_start]),
            float(morph_upper[coefficient_start]),
        )
        if control_coefficient_bounds is None:
            control_bounds = morph_control_bounds
        else:
            if not isinstance(control_coefficient_bounds, (tuple, list)) or len(control_coefficient_bounds) != 2:
                raise ValueError("control_coefficient_bounds must be a finite (lower, upper) pair.")
            control_bounds = tuple(float(value) for value in control_coefficient_bounds)
            if (
                not np.all(np.isfinite(control_bounds))
                or control_bounds[0] >= control_bounds[1]
            ):
                raise ValueError("control_coefficient_bounds must be finite and satisfy lower < upper.")
            if (
                control_bounds[0] < morph_control_bounds[0]
                or control_bounds[1] > morph_control_bounds[1]
            ):
                raise ValueError(
                    "control_coefficient_bounds must lie within the first morph shape-mode bounds."
                )

        self.morph_problem = morph_problem
        self.native_vlm_objective = native_vlm_objective
        self.lift_residual_scale = lift_scale
        self.moment_residual_scale = moment_scale
        self.flight_alpha_bounds = alpha_bounds
        self.control_coefficient_bounds = control_bounds
        self.n_design_parameters = int(n_modes) - 1

    @staticmethod
    def _bounded_value(value: Any, bounds: tuple[float, float], xp: Any) -> Any:
        lower, upper = bounds
        midpoint = 0.5 * (lower + upper)
        half_range = 0.5 * (upper - lower)
        return midpoint + half_range * xp.tanh(value)

    def _physical_controls(self, unconstrained_controls: Any, xp: Any) -> Any:
        values = xp.asarray(unconstrained_controls)
        alpha = (
            values[0]
            if self.flight_alpha_bounds is None
            else self._bounded_value(values[0], self.flight_alpha_bounds, xp)
        )
        control = self._bounded_value(
            values[1], self.control_coefficient_bounds, xp
        )
        return xp.stack((alpha, control))

    def _unconstrained_initial_controls(self, initial_controls: Any) -> np.ndarray:
        values = np.asarray(initial_controls, dtype=float)
        if values.shape != (2,) or not np.all(np.isfinite(values)):
            raise ValueError("initial_controls must be a finite [flight_alpha, control] vector.")
        output = np.array(values, copy=True)
        bounds = (self.flight_alpha_bounds, self.control_coefficient_bounds)
        for index, bound in enumerate(bounds):
            if bound is None:
                continue
            lower, upper = bound
            if values[index] < lower or values[index] > upper:
                raise ValueError(
                    f"initial control {index} lies outside its declared trim bounds."
                )
            midpoint = 0.5 * (lower + upper)
            half_range = 0.5 * (upper - lower)
            normalized = (values[index] - midpoint) / half_range
            normalized = np.clip(normalized, -1.0 + 1.0e-10, 1.0 - 1.0e-10)
            output[index] = np.arctanh(normalized)
        return output

    def _design_parameter_vector(self, design_parameters: Any, xp: Any) -> Any:
        if design_parameters is None:
            values = xp.zeros((self.n_design_parameters,))
        else:
            values = xp.asarray(design_parameters)
        if values.shape != (self.n_design_parameters,):
            raise ValueError(
                "design_parameters must contain one coefficient for every shape mode after the control mode."
            )
        return values

    def evaluate(
        self,
        controls: Any,
        morph_fraction: Any,
        *,
        xp: Any,
        design_parameters: Any = None,
    ) -> NativeVLMTrimEvaluation:
        """Evaluate CL, target CL, CM, CDi and scaled trim residuals.

        design_parameters contains coefficients for shape modes 1..N-1;
        shape mode zero is always the implicitly solved elevator/elevon mode.
        """
        trim_controls = xp.asarray(controls)
        if trim_controls.shape != (2,):
            raise ValueError("controls must be [flight_alpha, control_mode_coefficient].")
        fraction = xp.asarray(morph_fraction)
        if fraction.shape != ():
            raise ValueError("morph_fraction must be scalar.")
        parameters = self._design_parameter_vector(design_parameters, xp)

        if getattr(self.morph_problem, "has_flight_alpha", False):
            prefix = xp.stack((fraction, trim_controls[0], trim_controls[1]))
        else:
            prefix = xp.stack((fraction, trim_controls[1]))
        morph_design = xp.concatenate((prefix, parameters))
        native_design = xp.concatenate((
            xp.stack((fraction, trim_controls[1], trim_controls[0])),
            parameters,
        ))
        final_points, _ = self.morph_problem.geometry_points(
            morph_design, xp=xp
        )
        from .adapters.sectioned_vlm import sectioned_aircraft_to_vlm_distribution

        distribution = sectioned_aircraft_to_vlm_distribution(
            self.morph_problem.aircraft_a,
            final_points,
            n_cases=1,
            xp=xp,
            patch_order=self.morph_problem.patch_order,
        )
        result = self.native_vlm_objective.evaluate(distribution, native_design)
        lift = xp.reshape(xp.asarray(result.CLift), (-1,))[0]
        moment = xp.reshape(xp.asarray(result.CM), (-1,))[0]
        induced_drag = xp.reshape(xp.asarray(result.CDrag_induced), (-1,))[0]

        if self.weight_provider is None:
            target_lift = xp.asarray(self.target_lift_coefficient)
        else:
            reference_area = self.native_vlm_objective._reference_geometry(
                distribution, native_design, xp
            )[0]
            weight = xp.asarray(self.weight_provider(fraction, xp))
            if weight.shape != ():
                raise ValueError("weight_provider must return a scalar weight in newtons.")
            target_lift = weight / (self.dynamic_pressure * reference_area)

        residual = xp.stack((
            (lift - target_lift) / self.lift_residual_scale,
            moment / self.moment_residual_scale,
        ))
        return NativeVLMTrimEvaluation(
            lift_coefficient=lift,
            target_lift_coefficient=target_lift,
            pitching_moment_coefficient=moment,
            induced_drag_coefficient=induced_drag,
            residual=residual,
        )

    def residual(
        self,
        controls: Any,
        morph_fraction: Any,
        design_parameters: Any = None,
    ) -> Any:
        """JAX residual callback compatible with solve_trim()."""
        try:
            import jax.numpy as jnp
        except ImportError as error:
            raise ImportError(
                "NativeVLMTrimProblem.residual requires the optional JAX dependency."
            ) from error
        return self.evaluate(
            controls,
            morph_fraction,
            design_parameters=design_parameters,
            xp=jnp,
        ).residual

    def solve(
        self,
        morph_fraction: Any,
        initial_controls: Any,
        *,
        design_parameters: Any = None,
        **solver_options: Any,
    ) -> TrimResult:
        """Solve bounded [flight alpha, elevator/elevon coefficient] at one layout."""
        try:
            import jax.numpy as jnp
        except ImportError as error:
            raise ImportError(
                "NativeVLMTrimProblem.solve requires the optional JAX dependency."
            ) from error

        parameters = self._design_parameter_vector(design_parameters, jnp)
        initial_unconstrained = jnp.asarray(
            self._unconstrained_initial_controls(initial_controls)
        )

        def unconstrained_residual(values, fraction, shape_parameters):
            physical = self._physical_controls(values, jnp)
            return self.evaluate(
                physical,
                fraction,
                design_parameters=shape_parameters,
                xp=jnp,
            ).residual

        root = solve_trim(
            unconstrained_residual,
            initial_unconstrained,
            morph_fraction,
            parameters,
            **solver_options,
        )
        physical_controls = self._physical_controls(root.controls, jnp)
        final_evaluation = self.evaluate(
            physical_controls,
            morph_fraction,
            design_parameters=parameters,
            xp=jnp,
        )
        residual_norm = jnp.linalg.norm(final_evaluation.residual, ord=jnp.inf)
        converged = jnp.logical_and(
            root.converged,
            jnp.logical_and(
                jnp.all(jnp.isfinite(physical_controls)),
                jnp.all(jnp.isfinite(final_evaluation.residual)),
            ),
        )
        return TrimResult(
            controls=physical_controls,
            residual=final_evaluation.residual,
            residual_norm=residual_norm,
            converged=converged,
        )

    def evaluate_trimmed(
        self,
        morph_fraction: Any,
        initial_controls: Any,
        *,
        design_parameters: Any = None,
        **solver_options: Any,
    ) -> NativeVLMTrimSolution:
        """Return bounded trim controls and native VLM coefficients."""
        trim_result = self.solve(
            morph_fraction,
            initial_controls,
            design_parameters=design_parameters,
            **solver_options,
        )
        try:
            import jax.numpy as jnp
        except ImportError as error:
            raise ImportError(
                "NativeVLMTrimProblem.evaluate_trimmed requires JAX."
            ) from error
        evaluation = self.evaluate(
            trim_result.controls,
            morph_fraction,
            design_parameters=design_parameters,
            xp=jnp,
        )
        return NativeVLMTrimSolution(trim=trim_result, evaluation=evaluation)

    def trimmed_induced_drag(
        self,
        morph_fraction: Any,
        initial_controls: Any,
        *,
        design_parameters: Any = None,
        **solver_options: Any,
    ) -> Any:
        """Return CDi after implicit trim; differentiable in layout and shape."""
        return self.evaluate_trimmed(
            morph_fraction,
            initial_controls,
            design_parameters=design_parameters,
            **solver_options,
        ).evaluation.induced_drag_coefficient


@dataclass(frozen=True)
class TrimmedMorphOptimizationResult:
    """Host-side summary of an optimization performed through implicit trim."""

    design: np.ndarray
    objective: float
    components: dict[str, float]
    trim_controls: np.ndarray
    iterations: int
    converged: bool
    trim_converged: bool
    gradient_norm: float
    objective_history: tuple[float, ...]


class TrimmedMorphOptimizationProblem:
    """Optimize layout and non-control shape modes while solving trim internally.

    The design vector is [layout_fraction, shape_mode_1, ..., shape_mode_n].
    Shape mode zero is reserved for the longitudinal control command and is
    solved together with flight angle of attack by NativeVLMTrimProblem. Every
    objective evaluation therefore evaluates the native VLM at a converged
    (or explicitly reported non-converged) trim state.
    """

    def __init__(
        self,
        trim_problem: NativeVLMTrimProblem,
        initial_controls: Any,
        *,
        layout_bounds: tuple[float, float] = (0.0, 1.0),
        initial_layout_fraction: float = 0.5,
        design_parameter_bounds: tuple[Any, Any] | None = None,
        initial_design_parameters: Any = None,
        control_effort_weight: float = 0.0,
        design_regularization_weight: float = 0.0,
        trim_failure_penalty: float = 1.0e3,
        solver_options: dict[str, Any] | None = None,
    ) -> None:
        if not callable(getattr(trim_problem, "evaluate_trimmed", None)):
            raise TypeError("trim_problem must provide evaluate_trimmed().")
        if not isinstance(layout_bounds, (tuple, list)) or len(layout_bounds) != 2:
            raise ValueError("layout_bounds must be a (lower, upper) pair.")
        layout_lower, layout_upper = map(float, layout_bounds)
        if (
            not np.all(np.isfinite([layout_lower, layout_upper]))
            or layout_lower < 0.0
            or layout_upper > 1.0
            or layout_lower >= layout_upper
        ):
            raise ValueError("layout_bounds must satisfy 0 <= lower < upper <= 1.")
        initial_layout = float(initial_layout_fraction)
        if not np.isfinite(initial_layout) or not layout_lower <= initial_layout <= layout_upper:
            raise ValueError("initial_layout_fraction must lie within layout_bounds.")

        n_parameters = int(trim_problem.n_design_parameters)
        morph_problem = trim_problem.morph_problem
        coefficient_start = int(morph_problem.shape_coefficient_start)
        all_lower = np.asarray(morph_problem.lower_bounds, dtype=float)[coefficient_start:]
        all_upper = np.asarray(morph_problem.upper_bounds, dtype=float)[coefficient_start:]
        if all_lower.size != n_parameters + 1 or all_upper.size != n_parameters + 1:
            raise ValueError("The trim morph problem's shape-mode bounds are inconsistent.")
        if design_parameter_bounds is None:
            parameter_lower, parameter_upper = all_lower[1:], all_upper[1:]
        else:
            if not isinstance(design_parameter_bounds, (tuple, list)) or len(design_parameter_bounds) != 2:
                raise ValueError("design_parameter_bounds must be a (lower, upper) pair.")
            parameter_lower = np.asarray(design_parameter_bounds[0], dtype=float)
            parameter_upper = np.asarray(design_parameter_bounds[1], dtype=float)
            if parameter_lower.shape != (n_parameters,) or parameter_upper.shape != (n_parameters,):
                raise ValueError(
                    f"design_parameter_bounds must each have shape ({n_parameters},)."
                )
            if (
                not np.all(np.isfinite(parameter_lower))
                or not np.all(np.isfinite(parameter_upper))
                or np.any(parameter_lower >= parameter_upper)
            ):
                raise ValueError("Every design parameter bound must be finite with lower < upper.")
            if np.any(parameter_lower < all_lower[1:]) or np.any(parameter_upper > all_upper[1:]):
                raise ValueError(
                    "design_parameter_bounds must lie within the corresponding morph shape-mode bounds."
                )

        if initial_design_parameters is None:
            parameters = np.clip(np.zeros(n_parameters), parameter_lower, parameter_upper)
        else:
            parameters = np.asarray(initial_design_parameters, dtype=float)
        if parameters.shape != (n_parameters,) or not np.all(np.isfinite(parameters)):
            raise ValueError(
                f"initial_design_parameters must be a finite vector of shape ({n_parameters},)."
            )
        if np.any(parameters < parameter_lower) or np.any(parameters > parameter_upper):
            raise ValueError("initial_design_parameters must lie within design_parameter_bounds.")

        effort_weight = float(control_effort_weight)
        regularization_weight = float(design_regularization_weight)
        failure_penalty = float(trim_failure_penalty)
        if not np.isfinite(effort_weight) or effort_weight < 0.0:
            raise ValueError("control_effort_weight must be finite and non-negative.")
        if not np.isfinite(regularization_weight) or regularization_weight < 0.0:
            raise ValueError("design_regularization_weight must be finite and non-negative.")
        if not np.isfinite(failure_penalty) or failure_penalty <= 0.0:
            raise ValueError("trim_failure_penalty must be finite and positive.")
        if solver_options is not None and not isinstance(solver_options, dict):
            raise TypeError("solver_options must be a dictionary or None.")

        controls = np.asarray(initial_controls, dtype=float)
        if controls.shape != (2,) or not np.all(np.isfinite(controls)):
            raise ValueError("initial_controls must be a finite [flight_alpha, control] vector.")

        self.trim_problem = trim_problem
        self.initial_controls = np.array(controls, copy=True)
        self.solver_options = dict(solver_options or {})
        self.control_effort_weight = effort_weight
        self.design_regularization_weight = regularization_weight
        self.trim_failure_penalty = failure_penalty
        self.lower_bounds = np.concatenate(([layout_lower], parameter_lower))
        self.upper_bounds = np.concatenate(([layout_upper], parameter_upper))
        self.initial_design = np.concatenate(([initial_layout], parameters))
        self.design_scales = np.maximum(
            np.maximum(np.abs(parameter_lower), np.abs(parameter_upper)),
            1.0e-12,
        )
        self.n_design_parameters = n_parameters

    @property
    def design_size(self) -> int:
        return int(self.initial_design.size)

    def objective_components(self, design: Any, *, xp: Any) -> dict[str, Any]:
        """Evaluate induced drag, trim health and regularization in JAX."""
        vector = xp.asarray(design)
        if vector.shape != (self.design_size,):
            raise ValueError(
                f"design must have shape ({self.design_size},); received {vector.shape}."
            )
        solution = self.trim_problem.evaluate_trimmed(
            vector[0],
            self.initial_controls,
            design_parameters=vector[1:],
            **self.solver_options,
        )
        induced_drag = xp.asarray(solution.evaluation.induced_drag_coefficient)
        control_effort = xp.asarray(solution.trim.controls[1]) ** 2
        residual_norm = xp.asarray(solution.trim.residual_norm)
        trim_converged = xp.asarray(solution.trim.converged)
        if self.n_design_parameters:
            normalized_parameters = vector[1:] / xp.asarray(self.design_scales)
            design_regularization = xp.mean(normalized_parameters**2)
        else:
            design_regularization = xp.asarray(0.0)
        failure = xp.where(
            trim_converged,
            xp.asarray(0.0),
            self.trim_failure_penalty + residual_norm**2,
        )
        total = (
            induced_drag
            + self.control_effort_weight * control_effort
            + self.design_regularization_weight * design_regularization
            + failure
        )
        return {
            "induced_drag": induced_drag,
            "control_effort": control_effort,
            "design_regularization": design_regularization,
            "trim_residual_norm": residual_norm,
            "trim_converged": xp.asarray(trim_converged, dtype=float),
            "trim_failure_penalty": failure,
            "total": total,
        }

    def objective(self, design: Any, *, xp: Any) -> Any:
        """Return the scalar trimmed objective suitable for JAX differentiation."""
        return self.objective_components(design, xp=xp)["total"]

    def minimize(
        self,
        *,
        initial_design: Any = None,
        max_iterations: int = 250,
        learning_rate: float = 0.02,
        gradient_tolerance: float = 1.0e-6,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1.0e-8,
        jit: bool = True,
    ) -> TrimmedMorphOptimizationResult:
        """Minimize trimmed induced drag with bounded Adam updates."""
        try:
            import jax
            import jax.numpy as jnp
        except ImportError as error:
            raise ImportError(
                "TrimmedMorphOptimizationProblem.minimize requires the optional JAX dependency."
            ) from error
        if isinstance(max_iterations, bool) or int(max_iterations) != max_iterations or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer.")
        lr = float(learning_rate)
        tolerance = float(gradient_tolerance)
        if not np.isfinite(lr) or lr <= 0.0:
            raise ValueError("learning_rate must be finite and positive.")
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("gradient_tolerance must be finite and non-negative.")
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError("Adam beta values must lie in [0, 1).")
        if not np.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("epsilon must be finite and positive.")

        start = self.initial_design if initial_design is None else np.asarray(initial_design, dtype=float)
        if start.shape != (self.design_size,) or not np.all(np.isfinite(start)):
            raise ValueError(
                f"initial_design must be a finite vector of shape ({self.design_size},)."
            )
        if np.any(start < self.lower_bounds) or np.any(start > self.upper_bounds):
            raise ValueError("initial_design must lie within the declared design bounds.")

        lower = jnp.asarray(self.lower_bounds)
        upper = jnp.asarray(self.upper_bounds)
        design = jnp.asarray(start)
        value_and_grad = jax.value_and_grad(
            lambda vector: self.objective(vector, xp=jnp)
        )
        if jit:
            value_and_grad = jax.jit(value_and_grad)

        first_moment = jnp.zeros_like(design)
        second_moment = jnp.zeros_like(design)
        history: list[float] = []
        converged = False
        gradient_norm = float("inf")
        iterations = 0

        for iteration in range(1, int(max_iterations) + 1):
            value, gradient = value_and_grad(design)
            value_float = float(np.asarray(value))
            gradient_host = np.asarray(gradient, dtype=float)
            design_host = np.asarray(design, dtype=float)
            if not np.isfinite(value_float) or not np.all(np.isfinite(gradient_host)):
                raise FloatingPointError(
                    f"Non-finite trimmed objective or gradient at iteration {iteration}."
                )
            projected_gradient = np.array(gradient_host, copy=True)
            projected_gradient[
                (design_host <= self.lower_bounds + 1.0e-12) & (gradient_host > 0.0)
            ] = 0.0
            projected_gradient[
                (design_host >= self.upper_bounds - 1.0e-12) & (gradient_host < 0.0)
            ] = 0.0
            gradient_norm = float(np.linalg.norm(projected_gradient))
            history.append(value_float)
            iterations = iteration
            if gradient_norm <= tolerance:
                converged = True
                break

            first_moment = beta1 * first_moment + (1.0 - beta1) * gradient
            second_moment = beta2 * second_moment + (1.0 - beta2) * gradient * gradient
            first_hat = first_moment / (1.0 - beta1**iteration)
            second_hat = second_moment / (1.0 - beta2**iteration)
            design = jnp.clip(
                design - lr * first_hat / (jnp.sqrt(second_hat) + epsilon),
                lower,
                upper,
            )

        final_components = self.objective_components(design, xp=jnp)
        final_solution = self.trim_problem.evaluate_trimmed(
            design[0],
            self.initial_controls,
            design_parameters=design[1:],
            **self.solver_options,
        )
        final_gradient = np.asarray(value_and_grad(design)[1], dtype=float)
        final_design = np.asarray(design, dtype=float)
        projected_final = np.array(final_gradient, copy=True)
        projected_final[
            (final_design <= self.lower_bounds + 1.0e-12) & (final_gradient > 0.0)
        ] = 0.0
        projected_final[
            (final_design >= self.upper_bounds - 1.0e-12) & (final_gradient < 0.0)
        ] = 0.0
        gradient_norm = float(np.linalg.norm(projected_final))
        trim_converged = bool(np.asarray(final_solution.trim.converged))
        converged = bool(converged or gradient_norm <= tolerance) and trim_converged

        return TrimmedMorphOptimizationResult(
            design=final_design,
            objective=float(np.asarray(final_components["total"])),
            components={
                key: float(np.asarray(value))
                for key, value in final_components.items()
            },
            trim_controls=np.asarray(final_solution.trim.controls, dtype=float),
            iterations=iterations,
            converged=converged,
            trim_converged=trim_converged,
            gradient_norm=gradient_norm,
            objective_history=tuple(history),
        )
