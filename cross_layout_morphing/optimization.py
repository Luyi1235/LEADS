"""Differentiable design and optimization interface for cross-layout morphs.

This module connects fixed-topology geometry, optional C0/C1 seam treatment,
and the sectioned RCAIDE VLM lattice builder to a user-supplied differentiable
aerodynamic objective. The pinned RCAIDE subsonic VLM has a JAX geometry path
and can be used through the NativeRCAIDEVLMObjective adapter. Native solver
gradients must still be checked against finite differences for each supported
configuration and remain limited to the solver's implemented physics.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .adapters.sectioned_vlm import sectioned_aircraft_to_vlm_distribution
from .geometry.aircraft import (
    AircraftGeometry,
    assert_compatible_aircraft_geometries,
    morph_aircraft_points,
)
from .geometry.constraints import (
    constrain_aircraft_seams,
    project_aircraft_seam_tangents,
    seam_constraint_penalty,
)
from .geometry.quality import PatchSeam
from .geometry.tangents import seam_tangent_penalty


ArrayObjective = Callable[[Any, Any], Any]


def _finite_nonnegative(value: float, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return result


def _coefficient_vector(value: Any, n_modes: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        array = np.full(n_modes, float(array), dtype=float)
    if array.shape != (n_modes,):
        raise ValueError(f"{name} must be scalar or have shape ({n_modes},).")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


@dataclass(frozen=True)
class MorphOptimizationResult:
    """Host-side summary returned by MorphOptimizationProblem.minimize."""

    design: np.ndarray
    objective: float
    components: Mapping[str, float]
    iterations: int
    converged: bool
    gradient_norm: float
    objective_history: tuple[float, ...]


class MorphOptimizationProblem:
    """Compose morph parameters, shape modes, VLM fields, and objective terms.

    The design vector is [layout_fraction, c_0, ...] by default. When
    flight_alpha_bounds is supplied it becomes
    [layout_fraction, flight_alpha, c_0, ...]. Flight angle of attack is in
    radians and is independent of the layout interpolation fraction.
    Each shape-mode coefficient scales a caller-supplied displacement basis
    in metres. The basis has one array per patch with shape
    (n_modes, n_span, n_curve, 3).

    aerodynamic_objective receives (vlm_distribution, design_vector) and
    must return one scalar using the supplied array namespace. It may be a
    differentiable VLM surrogate or NativeRCAIDEVLMObjective. The pinned
    native RCAIDE subsonic VLM supports JAX geometry differentiation through
    its array-namespace path; use the native gradient-validation script and
    finite-difference checks before relying on gradients for a new setup.
    """

    def __init__(
        self,
        aircraft_a: AircraftGeometry,
        aircraft_b: AircraftGeometry,
        aerodynamic_objective: ArrayObjective,
        *,
        seams: Mapping[str, PatchSeam] | None = None,
        patch_order: Sequence[str] | None = None,
        seam_scale_provider: Callable[[Any, Any], Mapping[str, tuple[Any, Any]]] | None = None,
        shape_modes: Mapping[str, Any] | None = None,
        shape_mode_provider: Callable[[Any, Any], Mapping[str, Any]] | None = None,
        n_shape_modes: int | None = None,
        initial_alpha: float = 0.5,
        alpha_bounds: tuple[float, float] = (0.0, 1.0),
        flight_alpha_bounds: tuple[float, float] | None = None,
        initial_flight_alpha: float = 0.0,
        coefficient_bounds: tuple[Any, Any] = (-1.0, 1.0),
        mode_regularization_weights: Any = 1.0,
        n_cases: int = 1,
        length_scale: float = 1.0,
        enforce_c0: bool = True,
        project_c1: bool = False,
        c0_penalty_weight: float = 0.0,
        c1_penalty_weight: float = 0.0,
        projection_penalty_weight: float = 0.0,
        shape_regularization_weight: float = 0.0,
    ) -> None:
        assert_compatible_aircraft_geometries(aircraft_a, aircraft_b)
        if patch_order is None:
            ordered_patch_ids = aircraft_a.patch_ids
        else:
            if isinstance(patch_order, (str, bytes)) or not isinstance(patch_order, Sequence):
                raise TypeError("patch_order must be a sequence of patch IDs or None.")
            ordered_patch_ids = tuple(patch_order)
            if (
                len(ordered_patch_ids) != len(aircraft_a.patch_ids)
                or len(set(ordered_patch_ids)) != len(ordered_patch_ids)
                or set(ordered_patch_ids) != set(aircraft_a.patch_ids)
            ):
                raise ValueError("patch_order must contain every patch ID exactly once.")
        if not callable(aerodynamic_objective):
            raise TypeError("aerodynamic_objective must be callable.")
        if isinstance(n_cases, bool) or int(n_cases) != n_cases or n_cases < 1:
            raise ValueError("n_cases must be a positive integer.")
        scale = float(length_scale)
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("length_scale must be finite and positive.")

        if not isinstance(alpha_bounds, (tuple, list)) or len(alpha_bounds) != 2:
            raise ValueError("alpha_bounds must be a (lower, upper) pair.")
        alpha_lower, alpha_upper = map(float, alpha_bounds)
        if (
            not np.isfinite(alpha_lower)
            or not np.isfinite(alpha_upper)
            or alpha_lower < 0.0
            or alpha_upper > 1.0
            or alpha_lower >= alpha_upper
        ):
            raise ValueError("alpha_bounds must satisfy 0 <= lower < upper <= 1.")
        if not np.isfinite(initial_alpha) or not alpha_lower <= initial_alpha <= alpha_upper:
            raise ValueError("initial_alpha must lie within alpha_bounds.")

        if flight_alpha_bounds is None:
            flight_alpha_limits = None
            flight_alpha_value = float(initial_flight_alpha)
            if not np.isfinite(flight_alpha_value):
                raise ValueError("initial_flight_alpha must be finite.")
        else:
            if not isinstance(flight_alpha_bounds, (tuple, list)) or len(flight_alpha_bounds) != 2:
                raise ValueError("flight_alpha_bounds must be a (lower, upper) pair in radians.")
            flight_lower, flight_upper = map(float, flight_alpha_bounds)
            if (
                not np.isfinite(flight_lower)
                or not np.isfinite(flight_upper)
                or flight_lower >= flight_upper
            ):
                raise ValueError("flight_alpha_bounds must be finite and satisfy lower < upper.")
            flight_alpha_value = float(initial_flight_alpha)
            if not np.isfinite(flight_alpha_value) or not flight_lower <= flight_alpha_value <= flight_upper:
                raise ValueError("initial_flight_alpha must lie within flight_alpha_bounds.")
            flight_alpha_limits = (flight_lower, flight_upper)

        if seams is not None and not isinstance(seams, Mapping):
            raise TypeError("seams must be a mapping or None.")
        seam_map = {} if seams is None else dict(seams)
        for seam_id, seam in seam_map.items():
            if not isinstance(seam, PatchSeam) or seam_id != seam.seam_id:
                raise ValueError("seams must map each seam ID to its matching PatchSeam.")
        if project_c1 and not seam_map:
            raise ValueError("C1 projection requires at least one declared seam.")
        if project_c1 and not any(seam.c1_required for seam in seam_map.values()):
            raise ValueError("project_c1 requires at least one C1-required seam.")
        if seam_scale_provider is not None and not callable(seam_scale_provider):
            raise TypeError("seam_scale_provider must be callable or None.")

        if shape_mode_provider is not None:
            if not callable(shape_mode_provider):
                raise TypeError("shape_mode_provider must be callable or None.")
            if shape_modes is not None:
                raise ValueError("Use shape_modes or shape_mode_provider, not both.")
            if (
                isinstance(n_shape_modes, bool)
                or n_shape_modes is None
                or int(n_shape_modes) != n_shape_modes
                or n_shape_modes < 1
            ):
                raise ValueError("n_shape_modes must be a positive integer with a dynamic provider.")
            basis = {}
            n_modes = int(n_shape_modes)
        else:
            if n_shape_modes is not None:
                raise ValueError("n_shape_modes is only valid with shape_mode_provider.")
            if shape_modes is None:
                basis = {
                    patch_id: np.zeros(
                        (0,) + aircraft_a.patches[patch_id].surface.points.shape,
                        dtype=float,
                    )
                    for patch_id in aircraft_a.patch_ids
                }
                n_modes = 0
            else:
                if not isinstance(shape_modes, Mapping):
                    raise TypeError("shape_modes must map every patch ID to a basis array.")
                if set(shape_modes) != set(aircraft_a.patch_ids):
                    raise ValueError("shape_modes must contain exactly one basis per patch.")
                basis = {}
                mode_counts = set()
                for patch_id in aircraft_a.patch_ids:
                    values = np.asarray(shape_modes[patch_id], dtype=float)
                    expected_tail = aircraft_a.patches[patch_id].surface.points.shape
                    if values.ndim != 4 or values.shape[1:] != expected_tail:
                        raise ValueError(
                            f"Shape modes for {patch_id!r} must have shape "
                            f"(n_modes, {expected_tail[0]}, {expected_tail[1]}, 3)."
                        )
                    if not np.all(np.isfinite(values)):
                        raise ValueError(f"Shape modes for {patch_id!r} must be finite.")
                    mode_counts.add(values.shape[0])
                    basis[patch_id] = np.array(values, copy=True)
                if len(mode_counts) != 1:
                    raise ValueError("Every patch must use the same number of shape modes.")
                n_modes = mode_counts.pop()

        if not isinstance(coefficient_bounds, (tuple, list)) or len(coefficient_bounds) != 2:
            raise ValueError("coefficient_bounds must be a (lower, upper) pair.")
        coefficient_lower = _coefficient_vector(
            coefficient_bounds[0], n_modes, "coefficient lower bounds"
        )
        coefficient_upper = _coefficient_vector(
            coefficient_bounds[1], n_modes, "coefficient upper bounds"
        )
        if np.any(coefficient_lower >= coefficient_upper):
            raise ValueError("Every coefficient lower bound must be below its upper bound.")
        regularization = _coefficient_vector(
            mode_regularization_weights, n_modes, "mode_regularization_weights"
        )
        if np.any(regularization < 0.0):
            raise ValueError("mode_regularization_weights must be non-negative.")

        self.aircraft_a = aircraft_a
        self.aircraft_b = aircraft_b
        self.aerodynamic_objective = aerodynamic_objective
        self.patch_order = tuple(ordered_patch_ids)
        self.seams = seam_map
        self.seam_scale_provider = seam_scale_provider
        self.shape_modes = basis
        self.shape_mode_provider = shape_mode_provider
        self.n_modes = n_modes
        self.flight_alpha_bounds = flight_alpha_limits
        self.flight_alpha_index = 1 if flight_alpha_limits is not None else None
        self.shape_coefficient_start = 2 if flight_alpha_limits is not None else 1
        self.n_cases = int(n_cases)
        self.length_scale = scale
        self.enforce_c0 = bool(enforce_c0)
        self.project_c1 = bool(project_c1)
        self.c0_penalty_weight = _finite_nonnegative(c0_penalty_weight, "c0_penalty_weight")
        self.c1_penalty_weight = _finite_nonnegative(c1_penalty_weight, "c1_penalty_weight")
        self.projection_penalty_weight = _finite_nonnegative(
            projection_penalty_weight, "projection_penalty_weight"
        )
        self.shape_regularization_weight = _finite_nonnegative(
            shape_regularization_weight, "shape_regularization_weight"
        )
        self.mode_regularization_weights = regularization
        flight_lower_values = (
            np.asarray([], dtype=float)
            if flight_alpha_limits is None
            else np.asarray([flight_alpha_limits[0]], dtype=float)
        )
        flight_upper_values = (
            np.asarray([], dtype=float)
            if flight_alpha_limits is None
            else np.asarray([flight_alpha_limits[1]], dtype=float)
        )
        flight_initial_values = (
            np.asarray([], dtype=float)
            if flight_alpha_limits is None
            else np.asarray([flight_alpha_value], dtype=float)
        )
        self.lower_bounds = np.concatenate(
            ([alpha_lower], flight_lower_values, coefficient_lower)
        )
        self.upper_bounds = np.concatenate(
            ([alpha_upper], flight_upper_values, coefficient_upper)
        )
        self.initial_design = np.concatenate(
            ([float(initial_alpha)], flight_initial_values, np.zeros(n_modes, dtype=float))
        )

    @property
    def design_size(self) -> int:
        """Number of scalar design variables."""
        return self.shape_coefficient_start + self.n_modes

    @property
    def has_flight_alpha(self) -> bool:
        """Whether flight angle of attack is an independent design variable."""
        return self.flight_alpha_index is not None

    def geometry_points(self, design: Any, *, xp: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return final patch point arrays and the pre-projection arrays."""
        vector = xp.asarray(design)
        if vector.shape != (self.design_size,):
            raise ValueError(
                f"design must have shape ({self.design_size},); received {vector.shape}."
            )
        alpha = vector[0]
        coefficients = vector[self.shape_coefficient_start:]
        raw = morph_aircraft_points(
            self.aircraft_a, self.aircraft_b, alpha, xp=xp
        )
        if self.n_modes:
            mode_basis = (
                self.shape_mode_provider(alpha, xp)
                if self.shape_mode_provider is not None
                else self.shape_modes
            )
            if not isinstance(mode_basis, Mapping) or set(mode_basis) != set(self.aircraft_a.patch_ids):
                raise ValueError("The shape-mode provider must return one basis for every patch.")
            updated = {}
            for patch_id in self.aircraft_a.patch_ids:
                values = xp.asarray(mode_basis[patch_id])
                expected = (self.n_modes,) + self.aircraft_a.patches[patch_id].surface.points.shape
                if values.shape != expected:
                    raise ValueError(
                        f"Dynamic shape modes for {patch_id!r} must have shape {expected}; "
                        f"received {values.shape}."
                    )
                if xp is np and not np.all(np.isfinite(values)):
                    raise ValueError(f"Dynamic shape modes for {patch_id!r} must be finite.")
                updated[patch_id] = raw[patch_id] + xp.tensordot(
                    coefficients, values, axes=((0,), (0,))
                )
            raw = updated

        transverse_scales = (
            self.seam_scale_provider(alpha, xp)
            if self.seam_scale_provider is not None else None
        )
        if self.project_c1:
            final = project_aircraft_seam_tangents(
                raw, self.aircraft_a, self.seams, xp=xp,
                transverse_scales=transverse_scales,
            )
        elif self.enforce_c0 and self.seams:
            final = constrain_aircraft_seams(
                raw, self.aircraft_a, self.seams, xp=xp
            )
        else:
            final = raw
        return final, raw

    def objective_components(self, design: Any, *, xp: Any) -> dict[str, Any]:
        """Evaluate scalar objective terms without leaving the array namespace."""
        vector = xp.asarray(design)
        final_points, raw_points = self.geometry_points(vector, xp=xp)
        lattice = sectioned_aircraft_to_vlm_distribution(
            self.aircraft_a, final_points, n_cases=self.n_cases, xp=xp,
            patch_order=self.patch_order,
        )
        aerodynamic = xp.asarray(self.aerodynamic_objective(lattice, vector))
        if aerodynamic.shape != ():
            raise ValueError("aerodynamic_objective must return a scalar.")

        zero = xp.asarray(0.0)
        c0_penalty = (
            seam_constraint_penalty(
                final_points, self.aircraft_a, self.seams,
                length_scale=self.length_scale, xp=xp,
            )
            if self.seams else zero
        )
        required_c1 = {
            seam_id: seam for seam_id, seam in self.seams.items()
            if seam.c1_required
        }
        transverse_scales = (
            self.seam_scale_provider(vector[0], xp)
            if self.seam_scale_provider is not None else None
        )
        c1_penalty = (
            seam_tangent_penalty(
                final_points, self.aircraft_a, required_c1,
                length_scale=self.length_scale, xp=xp,
                transverse_scales=transverse_scales,
            )
            if required_c1 else zero
        )
        point_count = sum(
            int(np.prod(self.aircraft_a.patches[key].surface.points.shape))
            for key in self.aircraft_a.patch_ids
        )
        projection_penalty = sum(
            xp.sum((final_points[key] - raw_points[key]) ** 2)
            for key in self.aircraft_a.patch_ids
        ) / (point_count * self.length_scale * self.length_scale)
        coefficients = vector[self.shape_coefficient_start:]
        shape_regularization = (
            xp.sum(
                xp.asarray(self.mode_regularization_weights)
                * coefficients * coefficients
            ) / max(self.n_modes, 1)
            if self.n_modes else zero
        )
        total = (
            aerodynamic
            + self.c0_penalty_weight * c0_penalty
            + self.c1_penalty_weight * c1_penalty
            + self.projection_penalty_weight * projection_penalty
            + self.shape_regularization_weight * shape_regularization
        )
        return {
            "aerodynamic": aerodynamic,
            "c0_seam": c0_penalty,
            "c1_seam": c1_penalty,
            "projection": projection_penalty,
            "shape_regularization": shape_regularization,
            "total": total,
        }

    def objective(self, design: Any, *, xp: Any) -> Any:
        """Return the scalar objective suitable for jax.grad/jax.jit."""
        return self.objective_components(design, xp=xp)["total"]

    def minimize(
        self,
        *,
        initial_design: Any | None = None,
        max_iterations: int = 250,
        learning_rate: float = 0.03,
        gradient_tolerance: float = 1.0e-7,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1.0e-8,
        jit: bool = True,
    ) -> MorphOptimizationResult:
        """Minimize the differentiable objective with bounded Adam updates.

        JAX is imported lazily. The optimizer clips every iterate to the
        declared design bounds and returns the full objective history.
        """
        try:
            import jax
            import jax.numpy as jnp
        except ImportError as error:
            raise ImportError(
                "MorphOptimizationProblem.minimize requires the optional 'jax' dependency."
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

        start = self.initial_design if initial_design is None else np.asarray(
            initial_design, dtype=float
        )
        if start.shape != (self.design_size,) or not np.all(np.isfinite(start)):
            raise ValueError(
                f"initial_design must be a finite vector of shape ({self.design_size},)."
            )
        lower = jnp.asarray(self.lower_bounds)
        upper = jnp.asarray(self.upper_bounds)
        design = jnp.clip(jnp.asarray(start), lower, upper)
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
            gradient_norm = float(np.linalg.norm(np.asarray(gradient)))
            if not np.isfinite(value_float) or not np.isfinite(gradient_norm):
                raise FloatingPointError(
                    f"Non-finite objective or gradient at iteration {iteration}."
                )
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
                lower, upper,
            )

        final_components = self.objective_components(design, xp=jnp)
        final_objective = float(np.asarray(final_components["total"]))
        final_gradient = value_and_grad(design)[1]
        gradient_norm = float(np.linalg.norm(np.asarray(final_gradient)))
        converged = converged or gradient_norm <= tolerance
        return MorphOptimizationResult(
            design=np.asarray(design, dtype=float),
            objective=final_objective,
            components={
                key: float(np.asarray(value))
                for key, value in final_components.items()
            },
            iterations=iterations,
            converged=converged,
            gradient_norm=gradient_norm,
            objective_history=tuple(history),
        )
