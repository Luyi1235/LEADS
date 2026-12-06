"""Differentiable first-derivative continuity diagnostics for patch seams.

The module distinguishes positional closure (C0) from first-derivative
continuity (C1) in the declared seam parameterization. Transverse scales on
PatchSeam convert each patch's local normalized transverse coordinate to a
shared physical coordinate before cross-seam derivatives are compared.

All array operations accept NumPy or JAX NumPy. Geometry metadata and
parameter grids are host-side constants; point arrays may be JAX tracers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .aircraft import (
    AircraftGeometry,
    SurfacePatch,
    assert_compatible_aircraft_geometries,
    morph_aircraft_points,
)
from .constraints import _edge_parameter, _edge_points, _validated_seams
from .quality import PatchSeam
from .sections import SectionedSurface, validate_morph_parameter


@dataclass(frozen=True)
class SeamContinuityMetrics:
    """First-derivative mismatch statistics for one declared patch seam."""

    is_c1: bool
    is_c0: bool
    sample_count: int
    maximum_position_gap: float
    rms_position_gap: float
    position_tolerance: float
    maximum_along_tangent_gap: float
    rms_along_tangent_gap: float
    maximum_cross_tangent_gap: float
    rms_cross_tangent_gap: float
    maximum_along_relative_mismatch: float
    maximum_cross_relative_mismatch: float
    maximum_along_tangent_angle_deg: float
    maximum_cross_tangent_angle_deg: float
    relative_tolerance: float


def _differentiate_axis(values: Any, grid: np.ndarray, axis: int, xp: Any) -> Any:
    """Differentiate along one static grid axis with local 3-point stencils."""
    count = int(grid.size)
    if count < 2:
        raise ValueError("A derivative grid must contain at least two points.")

    derivatives = []
    for index in range(count):
        if count == 2:
            indices = (0, 1)
            delta = float(grid[1] - grid[0])
            weights = (-1.0 / delta, 1.0 / delta)
        else:
            if index == 0:
                indices = (0, 1, 2)
            elif index == count - 1:
                indices = (count - 3, count - 2, count - 1)
            else:
                indices = (index - 1, index, index + 1)
            x0, x1, x2 = (float(grid[item]) for item in indices)
            target = float(grid[index])
            weights = (
                (2.0 * target - x1 - x2) / ((x0 - x1) * (x0 - x2)),
                (2.0 * target - x0 - x2) / ((x1 - x0) * (x1 - x2)),
                (2.0 * target - x0 - x1) / ((x2 - x0) * (x2 - x1)),
            )
        derivative = sum(
            weight * xp.take(values, item, axis=axis)
            for item, weight in zip(indices, weights)
        )
        derivatives.append(derivative)
    return xp.stack(derivatives, axis=axis)


def _cross_edge_derivative(
    points: Any,
    edge: str,
    span_eta: np.ndarray,
    curve_eta: np.ndarray,
    xp: Any,
) -> Any:
    """Return the one-sided derivative normal to a boundary edge."""
    if edge.startswith("span_"):
        derivative = _differentiate_axis(points, span_eta, axis=0, xp=xp)
        return derivative[0, :, :] if edge == "span_start" else derivative[-1, :, :]
    derivative = _differentiate_axis(points, curve_eta, axis=1, xp=xp)
    return derivative[:, 0, :] if edge == "curve_start" else derivative[:, -1, :]


def _edge_start_sign(edge: str) -> float:
    return 1.0 if edge.endswith("_start") else -1.0


def _edge_end_sign(edge: str) -> float:
    return 1.0 if edge.endswith("_end") else -1.0


def _seam_derivative_pairs(
    points: Mapping[str, Any],
    geometry: AircraftGeometry,
    seam: PatchSeam,
    xp: Any,
) -> tuple[Any, Any, Any, Any]:
    patch_a = geometry.patches[seam.patch_a]
    patch_b = geometry.patches[seam.patch_b]
    surface_a = patch_a.surface
    surface_b = patch_b.surface

    edge_a = _edge_points(points[seam.patch_a], seam.edge_a)
    edge_b = _edge_points(points[seam.patch_b], seam.edge_b)
    cross_a = _cross_edge_derivative(
        points[seam.patch_a], seam.edge_a,
        surface_a.span_eta, surface_a.curve_eta, xp,
    )
    cross_b = _cross_edge_derivative(
        points[seam.patch_b], seam.edge_b,
        surface_b.span_eta, surface_b.curve_eta, xp,
    )

    parameter_a = _edge_parameter(surface_a, seam.edge_a)
    if seam.reverse_b:
        edge_b = edge_b[::-1, :]
        cross_b = cross_b[::-1, :]

    # Both seam curves are differentiated with respect to the same aligned
    # normalized seam parameter. _validated_seams has already checked grids.
    along_a = _differentiate_axis(edge_a, parameter_a, axis=0, xp=xp)
    along_b = _differentiate_axis(edge_b, parameter_a, axis=0, xp=xp)

    # A-side derivative points from patch A's interior toward the seam;
    # B-side derivative points from the seam into patch B's interior.
    cross_a = _edge_end_sign(seam.edge_a) * cross_a / seam.transverse_scale_a
    cross_b = _edge_start_sign(seam.edge_b) * cross_b / seam.transverse_scale_b
    return along_a, along_b, cross_a, cross_b


def aircraft_seam_continuity_residuals(
    points: Mapping[str, Any],
    geometry: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    *,
    xp: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Return along-seam and cross-seam first-derivative residual vectors.

    Residuals are parameterization-aware. The transverse scales specify
    physical length per unit local normalized transverse parameter; their
    defaults are suitable only when both patches use the same transverse scale.
    """
    if not isinstance(points, Mapping):
        raise TypeError("points must map patch IDs to point arrays.")
    if not isinstance(geometry, AircraftGeometry):
        raise TypeError("geometry must be an AircraftGeometry.")
    if set(points) != set(geometry.patch_ids):
        raise ValueError("points must contain exactly one array for every geometry patch.")
    if xp is None:
        xp = np

    validated = [
        seam
        for seam in _validated_seams(geometry, seams, reject_shared_nodes=False)
        if seam.c1_required
    ]
    if not validated:
        raise ValueError("At least one seam must have c1_required=True.")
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

    residuals: dict[str, dict[str, Any]] = {}
    for seam in validated:
        along_a, along_b, cross_a, cross_b = _seam_derivative_pairs(
            arrays, geometry, seam, xp
        )
        residuals[seam.seam_id] = {
            "along": along_a - along_b,
            "cross": cross_a - cross_b,
        }
    return residuals


def seam_continuity_penalty(
    points: Mapping[str, Any],
    geometry: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    *,
    length_scale: float = 1.0,
    xp: Any | None = None,
) -> Any:
    """Return a dimensionless mean-square C1 derivative mismatch penalty.

    Along-seam derivative residuals have length units and are divided by
    length_scale. Cross-seam derivatives are expressed per physical
    transverse length and are dimensionless.
    """
    scale = float(length_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("length_scale must be finite and strictly positive.")
    if xp is None:
        xp = np
    residuals = aircraft_seam_continuity_residuals(
        points, geometry, seams, xp=xp
    )
    total = 0.0
    count = 0
    for residual in residuals.values():
        along = residual["along"] / scale
        cross = residual["cross"]
        total = total + xp.sum(along * along) + xp.sum(cross * cross)
        count += int(along.shape[0] + cross.shape[0])
    return total / (3 * count)


def _relative_mismatch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    difference = np.linalg.norm(a - b, axis=-1)
    magnitude = np.maximum(
        np.linalg.norm(a, axis=-1),
        np.linalg.norm(b, axis=-1),
    )
    floor = np.finfo(float).eps * max(1.0, float(np.max(magnitude)))
    return difference / np.maximum(magnitude, floor)


def _angle_degrees(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    norm_a = np.linalg.norm(a, axis=-1)
    norm_b = np.linalg.norm(b, axis=-1)
    denominator = norm_a * norm_b
    dot = np.sum(a * b, axis=-1)
    cosine = np.divide(
        dot,
        denominator,
        out=np.ones_like(dot, dtype=float),
        where=denominator > np.finfo(float).tiny,
    )
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def aircraft_seam_continuity_metrics(
    aircraft: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    *,
    relative_tolerance: float = 5.0e-2,
    position_relative_tolerance: float = 1.0e-8,
) -> dict[str, SeamContinuityMetrics]:
    """Measure C0 closure and first-derivative continuity on each seam.

    The default 5% relative mismatch is a screening tolerance, not a universal
    aerodynamic acceptance criterion. Use grid-refinement studies before
    selecting a research-grade threshold.
    """
    tolerance = float(relative_tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("relative_tolerance must be finite and non-negative.")
    position_tolerance_fraction = float(position_relative_tolerance)
    if (
        not np.isfinite(position_tolerance_fraction)
        or position_tolerance_fraction < 0.0
    ):
        raise ValueError(
            "position_relative_tolerance must be finite and non-negative."
        )
    if not isinstance(aircraft, AircraftGeometry):
        raise TypeError("aircraft must be an AircraftGeometry.")

    points = {
        patch_id: aircraft.patches[patch_id].surface.points
        for patch_id in aircraft.patch_ids
    }
    validated = [
        seam
        for seam in _validated_seams(aircraft, seams, reject_shared_nodes=False)
        if seam.c1_required
    ]
    if not validated:
        raise ValueError("At least one seam must have c1_required=True.")
    report: dict[str, SeamContinuityMetrics] = {}
    for seam in validated:
        along_a, along_b, cross_a, cross_b = _seam_derivative_pairs(
            points, aircraft, seam, np
        )
        edge_a = _edge_points(points[seam.patch_a], seam.edge_a)
        edge_b = _edge_points(points[seam.patch_b], seam.edge_b)
        if seam.reverse_b:
            edge_b = edge_b[::-1, :]
        position_gaps = np.linalg.norm(edge_a - edge_b, axis=-1)
        seam_scale = float(np.linalg.norm(np.ptp(
            np.concatenate((edge_a, edge_b), axis=0), axis=0
        )))
        position_limit = position_tolerance_fraction * seam_scale
        is_c0 = bool(np.max(position_gaps) <= position_limit)
        along_gap = np.linalg.norm(along_a - along_b, axis=-1)
        cross_gap = np.linalg.norm(cross_a - cross_b, axis=-1)
        along_relative = _relative_mismatch(along_a, along_b)
        cross_relative = _relative_mismatch(cross_a, cross_b)
        along_angle = _angle_degrees(along_a, along_b)
        cross_angle = _angle_degrees(cross_a, cross_b)
        is_c1 = bool(
            is_c0
            and np.max(along_relative) <= tolerance
            and np.max(cross_relative) <= tolerance
        )
        report[seam.seam_id] = SeamContinuityMetrics(
            is_c1=is_c1,
            is_c0=is_c0,
            sample_count=int(along_gap.size),
            maximum_position_gap=float(np.max(position_gaps)),
            rms_position_gap=float(np.sqrt(np.mean(position_gaps**2))),
            position_tolerance=position_limit,
            maximum_along_tangent_gap=float(np.max(along_gap)),
            rms_along_tangent_gap=float(np.sqrt(np.mean(along_gap**2))),
            maximum_cross_tangent_gap=float(np.max(cross_gap)),
            rms_cross_tangent_gap=float(np.sqrt(np.mean(cross_gap**2))),
            maximum_along_relative_mismatch=float(np.max(along_relative)),
            maximum_cross_relative_mismatch=float(np.max(cross_relative)),
            maximum_along_tangent_angle_deg=float(np.max(along_angle)),
            maximum_cross_tangent_angle_deg=float(np.max(cross_angle)),
            relative_tolerance=tolerance,
        )
    return report


def assert_aircraft_seams_c1(
    aircraft: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    *,
    relative_tolerance: float = 5.0e-2,
    position_relative_tolerance: float = 1.0e-8,
) -> dict[str, SeamContinuityMetrics]:
    """Raise if any declared seam fails C0 closure or the C1 screening gate."""
    report = aircraft_seam_continuity_metrics(
        aircraft,
        seams,
        relative_tolerance=relative_tolerance,
        position_relative_tolerance=position_relative_tolerance,
    )
    invalid = {
        seam_id: metrics
        for seam_id, metrics in report.items()
        if not metrics.is_c1
    }
    if invalid:
        details = "; ".join(
            f"{seam_id}: C0 gap={metrics.maximum_position_gap:.3e} "
            f"(tol={metrics.position_tolerance:.3e}), "
            f"along mismatch={metrics.maximum_along_relative_mismatch:.3e}, "
            f"cross mismatch={metrics.maximum_cross_relative_mismatch:.3e}, "
            f"cross angle={metrics.maximum_cross_tangent_angle_deg:.2f} deg"
            for seam_id, metrics in invalid.items()
        )
        raise ValueError(f"Aircraft geometry contains non-C1 patch seams: {details}.")
    return report


def morphed_aircraft_seam_continuity_metrics(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    alpha: Any,
    *,
    relative_tolerance: float = 5.0e-2,
    position_relative_tolerance: float = 1.0e-8,
) -> dict[str, SeamContinuityMetrics]:
    """Evaluate C0/C1 continuity at a host-side intermediate morph fraction."""
    assert_compatible_aircraft_geometries(aircraft_a, aircraft_b)
    value = validate_morph_parameter(alpha)
    points = morph_aircraft_points(aircraft_a, aircraft_b, value, xp=np)
    patches = {}
    for patch_id in aircraft_a.patch_ids:
        source = aircraft_a.patches[patch_id]
        patches[patch_id] = SurfacePatch(
            patch_id=patch_id,
            role=source.role,
            surface=SectionedSurface(
                span_eta=source.surface.span_eta,
                curve_eta=source.surface.curve_eta,
                points=np.asarray(points[patch_id], dtype=float),
                name=f"{patch_id}_alpha_{value:g}",
            ),
            parent_id=source.parent_id,
        )
    geometry = AircraftGeometry(patches, name=f"morph_alpha_{value:g}")
    return aircraft_seam_continuity_metrics(
        geometry,
        seams,
        relative_tolerance=relative_tolerance,
        position_relative_tolerance=position_relative_tolerance,
    )
