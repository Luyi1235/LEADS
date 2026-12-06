"""First-derivative compatibility checks for declared patch seams."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .aircraft import (
    AircraftGeometry,
    assert_compatible_aircraft_geometries,
    morph_aircraft_points,
)
from .quality import PatchSeam, _validate_seam_tolerance


@dataclass(frozen=True)
class SeamTangentMetrics:
    """C1/G1 diagnostics based on one-sided finite differences."""

    is_c1_compatible: bool
    sample_count: int
    maximum_derivative_mismatch: float
    rms_derivative_mismatch: float
    maximum_relative_mismatch: float
    maximum_tangent_angle_error_degrees: float


def _one_sided_derivative(
    values: np.ndarray,
    parameter: np.ndarray,
    *,
    at_start: bool,
) -> np.ndarray:
    """Estimate a boundary derivative with a 3-point nonuniform stencil."""
    if parameter.size < 2:
        raise ValueError("A seam-normal parameter grid needs at least two stations.")
    if parameter.size == 2:
        if at_start:
            return (values[1] - values[0]) / (parameter[1] - parameter[0])
        return (values[-2] - values[-1]) / (parameter[-1] - parameter[-2])

    if at_start:
        h1 = float(parameter[1] - parameter[0])
        h2 = float(parameter[2] - parameter[1])
        return (
            -((2.0 * h1 + h2) / (h1 * (h1 + h2))) * values[0]
            + ((h1 + h2) / (h1 * h2)) * values[1]
            - (h1 / (h2 * (h1 + h2))) * values[2]
        )

    h1 = float(parameter[-1] - parameter[-2])
    h2 = float(parameter[-2] - parameter[-3])
    derivative_at_end = (
        ((2.0 * h1 + h2) / (h1 * (h1 + h2))) * values[-1]
        - ((h1 + h2) / (h1 * h2)) * values[-2]
        + (h1 / (h2 * (h1 + h2))) * values[-3]
    )
    return -derivative_at_end


def _inward_derivative(
    surface: Any,
    edge: str,
    scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return seam parameter and inward derivative in the common scale."""
    if edge == "span_start":
        derivative = _one_sided_derivative(
            surface.points, surface.span_eta, at_start=True
        )
        seam_parameter = surface.curve_eta
    elif edge == "span_end":
        derivative = _one_sided_derivative(
            surface.points, surface.span_eta, at_start=False
        )
        seam_parameter = surface.curve_eta
    elif edge == "curve_start":
        values = np.swapaxes(surface.points, 0, 1)
        derivative = _one_sided_derivative(
            values, surface.curve_eta, at_start=True
        )
        seam_parameter = surface.span_eta
    elif edge == "curve_end":
        values = np.swapaxes(surface.points, 0, 1)
        derivative = _one_sided_derivative(
            values, surface.curve_eta, at_start=False
        )
        seam_parameter = surface.span_eta
    else:
        raise ValueError(
            "edge must be span_start, span_end, curve_start or curve_end."
        )
    return seam_parameter, float(scale) * derivative


def compare_patch_seam_tangents(
    aircraft: AircraftGeometry,
    seam: PatchSeam,
    *,
    relative_tolerance: float = 1.0e-6,
) -> SeamTangentMetrics:
    """Compare inward derivatives; their sum must vanish for C1 matching.

    transverse_scale_a/b convert each patch's local transverse parameter
    derivative into one common parameter scale. A three-point one-sided
    stencil reduces the first-order bias caused by different mesh spacings.
    This remains a discrete boundary diagnostic, not a proof of continuous
    C1 smoothness between mesh nodes.
    """
    if not isinstance(aircraft, AircraftGeometry):
        raise TypeError("aircraft must be an AircraftGeometry.")
    if not isinstance(seam, PatchSeam):
        raise TypeError("seam must be a PatchSeam.")
    tolerance = _validate_seam_tolerance(relative_tolerance)
    if seam.patch_a not in aircraft.patches or seam.patch_b not in aircraft.patches:
        raise KeyError(f"Seam {seam.seam_id!r} references a missing patch.")

    surface_a = aircraft.patches[seam.patch_a].surface
    surface_b = aircraft.patches[seam.patch_b].surface
    parameter_a, derivative_a = _inward_derivative(
        surface_a, seam.edge_a, seam.transverse_scale_a
    )
    parameter_b, derivative_b = _inward_derivative(
        surface_b, seam.edge_b, seam.transverse_scale_b
    )
    if seam.reverse_b:
        parameter_b = 1.0 - parameter_b[::-1]
        derivative_b = derivative_b[::-1]
    if parameter_a.shape != parameter_b.shape or not np.allclose(
        parameter_a, parameter_b, rtol=0.0, atol=1.0e-10
    ):
        raise ValueError(
            "Tangent comparison requires matching normalized seam grids; "
            "resample patches first."
        )

    mismatch = np.linalg.norm(derivative_a + derivative_b, axis=1)
    magnitude_a = np.linalg.norm(derivative_a, axis=1)
    magnitude_b = np.linalg.norm(derivative_b, axis=1)
    reference = 0.5 * (magnitude_a + magnitude_b)
    relative = np.divide(
        mismatch,
        reference,
        out=np.full_like(mismatch, np.inf),
        where=reference > np.finfo(float).tiny,
    )
    cosine = np.divide(
        np.sum(derivative_a * derivative_b, axis=1),
        magnitude_a * magnitude_b,
        out=np.ones_like(magnitude_a),
        where=(magnitude_a * magnitude_b) > np.finfo(float).tiny,
    )
    angle_error = np.degrees(
        np.arccos(np.clip(-cosine, -1.0, 1.0))
    )
    return SeamTangentMetrics(
        is_c1_compatible=bool(np.max(relative) <= tolerance),
        sample_count=int(mismatch.size),
        maximum_derivative_mismatch=float(np.max(mismatch)),
        rms_derivative_mismatch=float(np.sqrt(np.mean(mismatch ** 2))),
        maximum_relative_mismatch=float(np.max(relative)),
        maximum_tangent_angle_error_degrees=float(np.max(angle_error)),
    )


def aircraft_seam_tangent_metrics(
    aircraft: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    *,
    relative_tolerance: float = 1.0e-6,
) -> dict[str, SeamTangentMetrics]:
    """Return tangent diagnostics keyed by seam ID."""
    if not isinstance(seams, Mapping) or not seams:
        raise ValueError("seams must be a non-empty mapping.")
    report: dict[str, SeamTangentMetrics] = {}
    for seam_id in sorted(seams):
        seam = seams[seam_id]
        if not isinstance(seam, PatchSeam):
            raise TypeError(f"Seam {seam_id!r} must be a PatchSeam.")
        if seam_id != seam.seam_id:
            raise ValueError(
                "Seam mapping key does not match seam ID."
            )
        report[seam_id] = compare_patch_seam_tangents(
            aircraft,
            seam,
            relative_tolerance=relative_tolerance,
        )
    return report


def assert_aircraft_seam_tangents_compatible(
    aircraft: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    *,
    relative_tolerance: float = 1.0e-6,
) -> dict[str, SeamTangentMetrics]:
    """Raise when any seam marked c1_required fails the derivative test."""
    report = aircraft_seam_tangent_metrics(
        aircraft,
        seams,
        relative_tolerance=relative_tolerance,
    )
    invalid = {
        key: value
        for key, value in report.items()
        if seams[key].c1_required and not value.is_c1_compatible
    }
    if invalid:
        details = "; ".join(
            f"{key}: relative mismatch={value.maximum_relative_mismatch:.6e}, "
            f"angle error={value.maximum_tangent_angle_error_degrees:.6g} deg"
            for key, value in invalid.items()
        )
        raise ValueError(f"C1-incompatible patch seams: {details}.")
    return report


def _array_inward_derivative(
    points: Any,
    surface: Any,
    edge: str,
    scale: Any,
    xp: Any,
) -> Any:
    """Array-namespace version of the same three-point boundary stencil."""
    if edge in ("span_start", "span_end"):
        values = points
        parameter = surface.span_eta
    elif edge in ("curve_start", "curve_end"):
        values = xp.swapaxes(points, 0, 1)
        parameter = surface.curve_eta
    else:
        raise ValueError(
            "edge must be span_start, span_end, curve_start or curve_end."
        )

    if parameter.size < 3:
        raise ValueError(
            "C1 tangent residuals require at least three transverse stations."
        )
    at_start = edge in ("span_start", "curve_start")
    if at_start:
        p0, p1, p2 = values[0], values[1], values[2]
        h1 = float(parameter[1] - parameter[0])
        h2 = float(parameter[2] - parameter[1])
    else:
        p0, p1, p2 = values[-1], values[-2], values[-3]
        h1 = float(parameter[-1] - parameter[-2])
        h2 = float(parameter[-2] - parameter[-3])

    c0 = -(2.0 * h1 + h2) / (h1 * (h1 + h2))
    c1 = (h1 + h2) / (h1 * h2)
    c2 = -h1 / (h2 * (h1 + h2))
    return scale * (c0 * p0 + c1 * p1 + c2 * p2)


def aircraft_seam_tangent_residuals(
    points: Mapping[str, Any],
    geometry: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    *,
    xp: Any | None = None,
    transverse_scales: Mapping[str, tuple[Any, Any]] | None = None,
) -> dict[str, Any]:
    """Return differentiable inward-derivative mismatch vectors per C1 seam.

    Residuals are dA_inward + dB_inward after applying the seam's transverse
    parameter scales and optional edge reversal. A C1-compatible seam has
    zero residual. Only seams marked c1_required=True contribute; positional
    seam closure is a separate constraint.
    """
    if not isinstance(points, Mapping):
        raise TypeError("points must map patch IDs to point arrays.")
    if not isinstance(geometry, AircraftGeometry):
        raise TypeError("geometry must be an AircraftGeometry.")
    if not isinstance(seams, Mapping):
        raise TypeError("seams must be a mapping.")
    if set(points) != set(geometry.patch_ids):
        raise ValueError(
            "points must contain exactly one array for every geometry patch."
        )
    if xp is None:
        xp = np
    if transverse_scales is not None:
        if not isinstance(transverse_scales, Mapping):
            raise TypeError("transverse_scales must be a mapping or None.")
        unknown_scales = set(transverse_scales) - set(seams)
        if unknown_scales:
            raise ValueError(
                f"transverse_scales contains unknown seam IDs: {sorted(unknown_scales)}"
            )

    arrays: dict[str, Any] = {}
    for patch_id in geometry.patch_ids:
        array = xp.asarray(points[patch_id])
        expected_shape = geometry.patches[patch_id].surface.points.shape
        if array.shape != expected_shape:
            raise ValueError(
                f"Point array for patch {patch_id!r} must have shape "
                f"{expected_shape}; received {array.shape}."
            )
        arrays[patch_id] = array

    residuals: dict[str, Any] = {}
    for seam_id in sorted(seams):
        seam = seams[seam_id]
        if not isinstance(seam, PatchSeam):
            raise TypeError(f"Seam {seam_id!r} must be a PatchSeam.")
        if seam_id != seam.seam_id:
            raise ValueError("Seam mapping key does not match seam ID.")
        if not seam.c1_required:
            continue
        if seam.patch_a not in geometry.patches or seam.patch_b not in geometry.patches:
            raise KeyError(f"Seam {seam_id!r} references a missing patch.")

        surface_a = geometry.patches[seam.patch_a].surface
        surface_b = geometry.patches[seam.patch_b].surface
        parameter_a = (
            surface_a.curve_eta
            if seam.edge_a in ("span_start", "span_end")
            else surface_a.span_eta
        )
        parameter_b = (
            surface_b.curve_eta
            if seam.edge_b in ("span_start", "span_end")
            else surface_b.span_eta
        )
        if seam.reverse_b:
            parameter_b = 1.0 - parameter_b[::-1]
        if parameter_a.shape != parameter_b.shape or not np.allclose(
            parameter_a, parameter_b, rtol=0.0, atol=1.0e-10
        ):
            raise ValueError(
                f"Seam {seam_id!r} must have matching normalized edge grids."
            )

        scale_pair = (
            transverse_scales[seam_id]
            if transverse_scales is not None and seam_id in transverse_scales
            else (seam.transverse_scale_a, seam.transverse_scale_b)
        )
        if not isinstance(scale_pair, (tuple, list)) or len(scale_pair) != 2:
            raise ValueError(
                f"transverse_scales[{seam_id!r}] must be a (scale_a, scale_b) pair."
            )
        scale_a, scale_b = scale_pair
        derivative_a = _array_inward_derivative(
            arrays[seam.patch_a],
            surface_a,
            seam.edge_a,
            scale_a,
            xp,
        )
        derivative_b = _array_inward_derivative(
            arrays[seam.patch_b],
            surface_b,
            seam.edge_b,
            scale_b,
            xp,
        )
        if seam.reverse_b:
            derivative_b = derivative_b[::-1, :]
        residuals[seam_id] = derivative_a + derivative_b
    return residuals


def seam_tangent_penalty(
    points: Mapping[str, Any],
    geometry: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    *,
    length_scale: float = 1.0,
    xp: Any | None = None,
    transverse_scales: Mapping[str, tuple[Any, Any]] | None = None,
) -> Any:
    """Return a dimensionless mean-squared C1 derivative mismatch penalty.

    The squared derivative residuals are averaged over all required seam
    samples and divided by length_scale**2. This is an array-only expression
    suitable for JAX objectives and gradients.
    """
    scale = float(length_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("length_scale must be finite and strictly positive.")
    if xp is None:
        xp = np
    residuals = aircraft_seam_tangent_residuals(
        points, geometry, seams, xp=xp,
        transverse_scales=transverse_scales,
    )
    if not residuals:
        return xp.asarray(0.0)
    numerator = sum(
        xp.sum(residual * residual)
        for residual in residuals.values()
    )
    sample_count = sum(residual.shape[0] for residual in residuals.values())
    return numerator / (sample_count * scale * scale)


def morphed_aircraft_seam_tangent_penalty(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    alpha: Any,
    *,
    length_scale: float = 1.0,
    xp: Any | None = None,
    transverse_scales: Mapping[str, tuple[Any, Any]] | None = None,
) -> Any:
    """Evaluate the differentiable C1 penalty on a linear aircraft morph."""
    assert_compatible_aircraft_geometries(aircraft_a, aircraft_b)
    points = morph_aircraft_points(
        aircraft_a, aircraft_b, alpha, xp=xp
    )
    return seam_tangent_penalty(
        points,
        aircraft_a,
        seams,
        length_scale=length_scale,
        xp=xp,
        transverse_scales=transverse_scales,
    )
