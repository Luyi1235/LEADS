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
    """Differentiable longitudinal trim model coupled to the native RCAIDE VLM.

    The morph model must contain exactly one shape mode representing its
    longitudinal control (for the reference pair, 737 tail elevator -> BWB
    main-wing elevator/elevon). Trim controls are [flight angle of attack,
    control-mode coefficient]. The morph fraction is an independent argument.

    The native VLM result supplies CLift, CM and CDrag_induced. The two
    equilibrium equations are lift-to-weight balance and zero pitching moment
    about the interpolated center of gravity. Use solve() to obtain the
    implicit-root TrimResult, or trimmed_induced_drag() to differentiate a
    drag objective through the converged trim.

    The pinned RCAIDE VLM angle kernels are dispatched through JAX only by the
    activation-aware private solver wrapper. Conditions providers must create
    fresh conditions and keep static Mach, beta, velocity and body rates as
    host NumPy arrays. This remains the subsonic body-frame AIC path.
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
    ) -> None:
        if not callable(getattr(morph_problem, "geometry_points", None)):
            raise TypeError("morph_problem must provide geometry_points().")
        if getattr(morph_problem, "n_modes", None) != 1:
            raise ValueError(
                "Longitudinal native VLM trim currently requires exactly one "
                "shape mode for the elevator/elevon control."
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
                raise ValueError(
                    "dynamic_pressure is only valid with weight_provider."
                )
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

        self.morph_problem = morph_problem
        self.native_vlm_objective = native_vlm_objective
        self.lift_residual_scale = lift_scale
        self.moment_residual_scale = moment_scale

    def evaluate(
        self,
        controls: Any,
        morph_fraction: Any,
        *,
        xp: Any,
    ) -> NativeVLMTrimEvaluation:
        """Evaluate CL, target CL, CM, CDi and scaled trim residuals."""
        trim_controls = xp.asarray(controls)
        if trim_controls.shape != (2,):
            raise ValueError("controls must be [flight_alpha, control_mode_coefficient].")
        fraction = xp.asarray(morph_fraction)
        if fraction.shape != ():
            raise ValueError("morph_fraction must be scalar.")

        if getattr(self.morph_problem, "has_flight_alpha", False):
            morph_design = xp.stack((fraction, trim_controls[0], trim_controls[1]))
        else:
            morph_design = xp.stack((fraction, trim_controls[1]))
        native_design = xp.stack((fraction, trim_controls[1], trim_controls[0]))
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

    def residual(self, controls: Any, morph_fraction: Any) -> Any:
        """JAX residual callback compatible with solve_trim()."""
        try:
            import jax.numpy as jnp
        except ImportError as error:
            raise ImportError(
                "NativeVLMTrimProblem.residual requires the optional JAX dependency."
            ) from error
        return self.evaluate(controls, morph_fraction, xp=jnp).residual

    def solve(
        self,
        morph_fraction: Any,
        initial_controls: Any,
        **solver_options: Any,
    ) -> TrimResult:
        """Solve [flight alpha, elevator/elevon coefficient] at one layout."""
        return solve_trim(
            self.residual,
            initial_controls,
            morph_fraction,
            **solver_options,
        )

    def evaluate_trimmed(
        self,
        morph_fraction: Any,
        initial_controls: Any,
        **solver_options: Any,
    ) -> NativeVLMTrimSolution:
        """Return converged controls and native VLM coefficients at trim."""
        trim_result = self.solve(
            morph_fraction, initial_controls, **solver_options
        )
        try:
            import jax.numpy as jnp
        except ImportError as error:
            raise ImportError(
                "NativeVLMTrimProblem.evaluate_trimmed requires JAX."
            ) from error
        evaluation = self.evaluate(
            trim_result.controls, morph_fraction, xp=jnp
        )
        return NativeVLMTrimSolution(trim=trim_result, evaluation=evaluation)

    def trimmed_induced_drag(
        self,
        morph_fraction: Any,
        initial_controls: Any,
        **solver_options: Any,
    ) -> Any:
        """Return CDi after implicit trim; differentiable w.r.t. morph_fraction."""
        return self.evaluate_trimmed(
            morph_fraction, initial_controls, **solver_options
        ).evaluation.induced_drag_coefficient
