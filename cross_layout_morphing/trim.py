"""Implicitly differentiable Newton trim solver for small aircraft systems.

The residual callback returns force/moment balance equations for a vector of
trim controls such as angle of attack and elevator/elevon deflection. JAX's
custom_root differentiates the converged root implicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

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
            regularized = jacobian + damping * jnp.eye(
                controls.shape[0], dtype=controls.dtype
            )
            step = jnp.linalg.solve(regularized, value)
            step_norm = jnp.linalg.norm(step)
            scale = jnp.minimum(
                1.0,
                maximum_step_norm / jnp.maximum(step_norm, 1.0e-30),
            )
            return iteration + 1, controls - scale * step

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
