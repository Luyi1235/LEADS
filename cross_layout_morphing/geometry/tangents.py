"""First-derivative compatibility checks for declared patch seams."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .aircraft import AircraftGeometry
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
