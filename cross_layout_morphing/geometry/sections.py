"""Fixed-grid, section-based geometry representation and morphing kernels.

A SectionedSurface stores ordered 3-D points on a set of constant-spanwise
sections. The first two point-array axes correspond to normalized span and
within-section curve parameters; the final axis stores global (x, y, z).

This module intentionally separates host-side geometry preparation
(NumPy validation/resampling) from the small array-only morphing kernel,
which can be traced by JAX.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


_GRID_TOL = 1.0e-10


def _validate_parameter_grid(values: Any, name: str) -> np.ndarray:
    """Return a validated normalized 1-D parameter grid.

    Grids must be strictly increasing, contain at least two samples, and
    include both normalized endpoints 0 and 1.
    """
    grid = np.asarray(values, dtype=float)
    if grid.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array.")
    if grid.size < 2:
        raise ValueError(f"{name} must contain at least two samples.")
    if not np.all(np.isfinite(grid)):
        raise ValueError(f"{name} must contain only finite values.")
    if np.any(np.diff(grid) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing.")
    if abs(float(grid[0])) > _GRID_TOL or abs(float(grid[-1]) - 1.0) > _GRID_TOL:
        raise ValueError(f"{name} must start at 0 and end at 1.")
    return np.array(grid, dtype=float, copy=True)


@dataclass(frozen=True)
class SectionedSurface:
    """A surface represented by ordered curves at normalized span stations.

    Parameters
    ----------
    span_eta:
        Strictly increasing normalized spanwise stations in [0, 1].
    curve_eta:
        Strictly increasing normalized coordinates along each section curve.
    points:
        Array with shape (n_span, n_curve, 3), storing global (x, y, z)
        coordinates. Point ordering must be consistent between layouts.
    name:
        Optional label used in diagnostics and examples.

    Notes
    -----
    This is a geometry data container, not an RCAIDE VLM lattice. The
    correspondence and orientation of points are supplied by the importer.
    """
    span_eta: np.ndarray
    curve_eta: np.ndarray
    points: np.ndarray
    name: str = "surface"

    def __post_init__(self) -> None:
        span_eta = _validate_parameter_grid(self.span_eta, "span_eta")
        curve_eta = _validate_parameter_grid(self.curve_eta, "curve_eta")
        points = np.asarray(self.points, dtype=float)

        expected_shape = (span_eta.size, curve_eta.size, 3)
        if points.shape != expected_shape:
            raise ValueError(
                "points must have shape "
                f"{expected_shape}; received {points.shape}."
            )
        if not np.all(np.isfinite(points)):
            raise ValueError("points must contain only finite coordinates.")

        span_eta.setflags(write=False)
        curve_eta.setflags(write=False)
        points = np.array(points, dtype=float, copy=True)
        points.setflags(write=False)

        object.__setattr__(self, "span_eta", span_eta)
        object.__setattr__(self, "curve_eta", curve_eta)
        object.__setattr__(self, "points", points)


def uniform_parameter_grid(
    n_span: int,
    n_curve: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create uniform normalized spanwise and section-curve grids."""
    if n_span < 2:
        raise ValueError("n_span must be at least 2.")
    if n_curve < 2:
        raise ValueError("n_curve must be at least 2.")
    return (
        np.linspace(0.0, 1.0, int(n_span)),
        np.linspace(0.0, 1.0, int(n_curve)),
    )


def resample_sectioned_surface(
    surface: SectionedSurface,
    target_span_eta: Any,
    target_curve_eta: Any,
    *,
    name: str | None = None,
) -> SectionedSurface:
    """Resample a surface onto a caller-supplied common parameter grid.

    Piecewise-linear interpolation is performed first along each section
    curve, then along the spanwise direction. This is a preprocessing step
    using NumPy; it is not intended to be differentiated with respect to
    the source grid or source geometry inside a JAX trace.
    """
    target_span = _validate_parameter_grid(target_span_eta, "target_span_eta")
    target_curve = _validate_parameter_grid(target_curve_eta, "target_curve_eta")

    source_points = surface.points
    curve_resampled = np.empty(
        (surface.span_eta.size, target_curve.size, 3), dtype=float
    )

    for axis in range(3):
        for i_span in range(surface.span_eta.size):
            curve_resampled[i_span, :, axis] = np.interp(
                target_curve,
                surface.curve_eta,
                source_points[i_span, :, axis],
            )

    output = np.empty((target_span.size, target_curve.size, 3), dtype=float)
    for axis in range(3):
        for i_curve in range(target_curve.size):
            output[:, i_curve, axis] = np.interp(
                target_span,
                surface.span_eta,
                curve_resampled[:, i_curve, axis],
            )

    return SectionedSurface(
        span_eta=target_span,
        curve_eta=target_curve,
        points=output,
        name=surface.name if name is None else name,
    )


def assert_compatible_surfaces(
    surface_a: SectionedSurface,
    surface_b: SectionedSurface,
) -> None:
    """Raise if two surfaces do not share identical parameter grids."""
    if surface_a.points.shape != surface_b.points.shape:
        raise ValueError(
            "The two surfaces must have the same point-array shape. "
            "Resample both onto a common grid first."
        )
    if not np.allclose(
        surface_a.span_eta, surface_b.span_eta, rtol=0.0, atol=_GRID_TOL
    ):
        raise ValueError("The two surfaces must share the same span_eta grid.")
    if not np.allclose(
        surface_a.curve_eta, surface_b.curve_eta, rtol=0.0, atol=_GRID_TOL
    ):
        raise ValueError("The two surfaces must share the same curve_eta grid.")


def validate_morph_parameter(alpha: Any) -> float:
    """Validate a host-side morph parameter in the closed interval [0, 1].

    Do not call this helper from inside jax.jit/jax.grad: converting a JAX
    tracer to a Python float is intentionally not supported. Enforce bounds
    through the optimizer or validate ordinary scalar inputs before tracing.
    """
    value = np.asarray(alpha, dtype=float)
    if value.ndim != 0:
        raise ValueError("alpha must be a scalar.")
    scalar = float(value)
    if not np.isfinite(scalar) or scalar < 0.0 or scalar > 1.0:
        raise ValueError("alpha must be finite and lie in [0, 1].")
    return scalar


def morph_section_points(
    points_a: Any,
    points_b: Any,
    alpha: Any,
    *,
    xp: Any | None = None,
) -> Any:
    """Linearly morph corresponding point arrays with an array namespace.

    The function contains only shape checks and array arithmetic, making it
    suitable for JAX tracing when called with xp=jax.numpy. alpha must be a
    scalar. Its [0, 1] bounds are enforced by the caller/optimizer.
    """
    if getattr(alpha, "ndim", 0) != 0:
        raise ValueError("alpha must be a scalar.")

    if xp is None:
        xp = np
    array_a = xp.asarray(points_a)
    array_b = xp.asarray(points_b)
    if array_a.shape != array_b.shape:
        raise ValueError("points_a and points_b must have identical shapes.")
    return array_a + alpha * (array_b - array_a)


def morph_surfaces(
    surface_a: SectionedSurface,
    surface_b: SectionedSurface,
    alpha: Any,
    *,
    xp: Any | None = None,
) -> Any:
    """Morph two pre-aligned surfaces and return the point array.

    The return value is an array rather than a SectionedSurface object so
    that JAX tracers can flow through the operation without NumPy conversion.
    """
    assert_compatible_surfaces(surface_a, surface_b)
    return morph_section_points(
        surface_a.points,
        surface_b.points,
        alpha,
        xp=xp,
    )
