"""Fixed-grid, section-based geometry representation and morphing kernels.

A SectionedSurface stores ordered 3-D points on a set of constant-spanwise
sections. The first two point-array axes correspond to normalized span and
within-section curve parameters; the final axis stores global (x, y, z).

This module intentionally separates host-side geometry preparation
(NumPy validation/resampling/partitioning) from the small array-only morphing
kernel, which can be traced by JAX.
"""

from __future__ import annotations

from collections.abc import Mapping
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
            raise ValueError("points must contain only finite values.")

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
    if isinstance(n_span, bool) or int(n_span) != n_span or n_span < 2:
        raise ValueError("n_span must be an integer of at least 2.")
    if isinstance(n_curve, bool) or int(n_curve) != n_curve or n_curve < 2:
        raise ValueError("n_curve must be an integer of at least 2.")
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


def slice_sectioned_surface(
    surface: SectionedSurface,
    span_eta_start: float,
    span_eta_end: float,
    *,
    n_span: int | None = None,
    name: str | None = None,
) -> SectionedSurface:
    """Extract a spanwise interval and reparameterize it onto local [0, 1].

    If n_span is omitted, existing source stations inside the interval are
    retained and interpolated boundary stations are inserted. If n_span is
    supplied, the interval is sampled uniformly with that many stations.

    This is a host-side NumPy preprocessing operation. It is useful for
    splitting a BWB VLM surface into centerbody and outer-wing patches before
    defining cross-layout patch correspondence.
    """
    if not isinstance(surface, SectionedSurface):
        raise TypeError("surface must be a SectionedSurface.")

    start = float(span_eta_start)
    end = float(span_eta_end)
    if not np.isfinite(start) or not np.isfinite(end):
        raise ValueError("Slice bounds must be finite.")
    if start < 0.0 or end > 1.0 or not start < end:
        raise ValueError("Slice bounds must satisfy 0 <= start < end <= 1.")

    if n_span is None:
        interior = surface.span_eta[
            (surface.span_eta > start + _GRID_TOL)
            & (surface.span_eta < end - _GRID_TOL)
        ]
        target_global = np.concatenate(([start], interior, [end]))
    else:
        if isinstance(n_span, bool) or int(n_span) != n_span or n_span < 2:
            raise ValueError("n_span must be an integer of at least 2.")
        target_global = np.linspace(start, end, int(n_span))

    output = np.empty(
        (target_global.size, surface.curve_eta.size, 3),
        dtype=float,
    )
    for axis in range(3):
        for i_curve in range(surface.curve_eta.size):
            output[:, i_curve, axis] = np.interp(
                target_global,
                surface.span_eta,
                surface.points[:, i_curve, axis],
            )

    local_span = (target_global - start) / (end - start)
    return SectionedSurface(
        span_eta=local_span,
        curve_eta=surface.curve_eta,
        points=output,
        name=(
            f"{surface.name}_slice_{start:g}_{end:g}"
            if name is None
            else name
        ),
    )


def partition_sectioned_surface(
    surface: SectionedSurface,
    partitions: Mapping[str, tuple[float, float]],
    *,
    n_span: int | Mapping[str, int] | None = None,
) -> dict[str, SectionedSurface]:
    """Split one surface into named contiguous spanwise patches.

    partitions maps each patch name to its source interval (start, end).
    Intervals must form an exact, non-overlapping cover of [0, 1]. n_span may
    be one shared station count, a per-partition mapping, or None to retain
    existing source stations with inserted cut boundaries.
    """
    if not isinstance(partitions, Mapping) or not partitions:
        raise ValueError("partitions must be a non-empty mapping.")

    ordered = sorted(partitions.items(), key=lambda item: float(item[1][0]))
    previous_end = 0.0
    for patch_name, interval in ordered:
        if not isinstance(patch_name, str) or not patch_name.strip():
            raise ValueError("Partition names must be non-empty strings.")
        if not isinstance(interval, (tuple, list)) or len(interval) != 2:
            raise ValueError(
                f"Partition {patch_name!r} must specify a (start, end) pair."
            )
        start, end = float(interval[0]), float(interval[1])
        if abs(start - previous_end) > _GRID_TOL:
            raise ValueError(
                "Partition intervals must be contiguous, non-overlapping, "
                "and cover [0, 1] without gaps."
            )
        if not start < end or start < 0.0 or end > 1.0:
            raise ValueError(f"Partition {patch_name!r} has invalid bounds.")
        previous_end = end

    if abs(previous_end - 1.0) > _GRID_TOL:
        raise ValueError("Partition intervals must cover the full [0, 1] span.")

    output: dict[str, SectionedSurface] = {}
    for patch_name, interval in ordered:
        if isinstance(n_span, Mapping):
            if patch_name not in n_span:
                raise ValueError(
                    f"n_span mapping is missing partition {patch_name!r}."
                )
            count = n_span[patch_name]
        else:
            count = n_span
        output[patch_name] = slice_sectioned_surface(
            surface,
            interval[0],
            interval[1],
            n_span=count,
            name=f"{surface.name}_{patch_name}",
        )
    if isinstance(n_span, Mapping) and set(n_span) != set(partitions):
        raise ValueError("n_span mapping must contain exactly the partition names.")
    return output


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
    if isinstance(alpha, (list, tuple)):
        raise ValueError("alpha must be a scalar.")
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
