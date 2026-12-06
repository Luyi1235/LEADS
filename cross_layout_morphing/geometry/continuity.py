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
from .constraints import (
    _edge_parameter,
    _edge_points,
    _validated_seams,
    constrain_aircraft_seams,
)
from .quality import PatchSeam
from .sections import SectionedSurface, validate_morph_parameter


@dataclass(frozen=True)
class SeamContinuityMetrics:
    """First-derivative mismatch statistics for one declared patch seam."""

    is_c1: bool
    is_c0: bool
    is_g1: bool
    maximum_tangent_plane_angle_deg: float | None
    degenerate_tangent_sample_count: int
    g1_angle_tolerance_deg: float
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
    maximum_tangent_plane_angle_deg: float
    degenerate_tangent_sample_count: int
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



def morphed_aircraft_seam_continuity_penalty(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    alpha: Any,
    *,
    length_scale: float = 1.0,
    xp: Any | None = None,
) -> Any:
    """Evaluate the differentiable C1 penalty directly on a morph fraction.

    alpha may be a JAX tracer. The caller/optimizer is responsible for
    constraining it to [0, 1]; no host-side scalar validation is performed.
    """
    assert_compatible_aircraft_geometries(aircraft_a, aircraft_b)
    if xp is None:
        xp = np
    points = morph_aircraft_points(
        aircraft_a, aircraft_b, alpha, xp=xp
    )
    return seam_continuity_penalty(
        points,
        aircraft_a,
        seams,
        length_scale=length_scale,
        xp=xp,
    )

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
    g1_angle_tolerance_deg: float = 2.0,
) -> dict[str, SeamContinuityMetrics]:
    """Measure C0, parameterized C1 and oriented tangent-plane G1 screening.

    The default 5% relative mismatch is a screening tolerance, not a universal
    aerodynamic acceptance criterion. Use grid-refinement studies before
    selecting a research-grade threshold.
    """
    angle_limit = float(g1_angle_tolerance_deg)
    if not np.isfinite(angle_limit) or not 0.0 <= angle_limit < 90.0:
        raise ValueError("g1_angle_tolerance_deg must be in [0, 90).")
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
        # Aligned along/transverse derivatives give consistently oriented
        # tangent planes even when the stored patch grids are reversed.
        normal_a = np.cross(along_a, cross_a)
        normal_b = np.cross(along_b, cross_b)
        norm_a = np.linalg.norm(normal_a, axis=-1)
        norm_b = np.linalg.norm(normal_b, axis=-1)
        scale_a = np.linalg.norm(along_a, axis=-1) * np.linalg.norm(cross_a, axis=-1)
        scale_b = np.linalg.norm(along_b, axis=-1) * np.linalg.norm(cross_b, axis=-1)
        regular = ((norm_a > 1e-8 * scale_a) & (norm_b > 1e-8 * scale_b))
        degenerate_count = int(np.count_nonzero(~regular))
        max_plane_angle = None
        if np.any(regular):
            unit_a = normal_a[regular] / norm_a[regular, None]
            unit_b = normal_b[regular] / norm_b[regular, None]
            angles = np.degrees(np.arctan2(
                np.linalg.norm(np.cross(unit_a, unit_b), axis=-1),
                np.sum(unit_a * unit_b, axis=-1),
            ))
            max_plane_angle = float(np.max(angles))
        is_g1 = bool(is_c0 and degenerate_count == 0
                     and max_plane_angle is not None and max_plane_angle <= angle_limit)
        is_c1 = bool(
            is_c0
            and degenerate_count == 0
            and np.max(along_relative) <= tolerance
            and np.max(cross_relative) <= tolerance
        )
        report[seam.seam_id] = SeamContinuityMetrics(
            is_c1=is_c1,
            is_c0=is_c0,
            is_g1=is_g1,
            maximum_tangent_plane_angle_deg=max_plane_angle,
            degenerate_tangent_sample_count=degenerate_count,
            g1_angle_tolerance_deg=angle_limit,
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
            maximum_tangent_plane_angle_deg=float(np.max(tangent_plane_angles)),
            degenerate_tangent_sample_count=int(np.count_nonzero(degenerate_tangent)),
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



def _boundary_nearest_derivative_weight(
    grid: np.ndarray,
    edge: str,
) -> float:
    """Coefficient of the first interior sample in the boundary derivative."""
    count = int(grid.size)
    if count < 2:
        raise ValueError("A transverse parameter grid must contain at least two points.")
    if count == 2:
        delta = float(grid[1] - grid[0])
        return 1.0 / delta if edge.endswith("_start") else -1.0 / delta

    if edge.endswith("_start"):
        indices = (0, 1, 2)
        target = float(grid[0])
    else:
        indices = (count - 3, count - 2, count - 1)
        target = float(grid[-1])
    x0, x1, x2 = (float(grid[index]) for index in indices)
    return (
        (2.0 * target - x0 - x2)
        / ((x1 - x0) * (x1 - x2))
    )


def _interior_adjustment_nodes(
    shape: tuple[int, ...],
    edge: str,
) -> set[tuple[int, int]]:
    n_span, n_curve = shape[:2]
    if edge.startswith("span_") and n_span < 3:
        raise ValueError(
            "C1 tangent projection requires at least three spanwise samples."
        )
    if edge.startswith("curve_") and n_curve < 3:
        raise ValueError(
            "C1 tangent projection requires at least three curve samples."
        )
    if edge == "span_start":
        return {(1, j) for j in range(n_curve)}
    if edge == "span_end":
        return {(n_span - 2, j) for j in range(n_curve)}
    if edge == "curve_start":
        return {(i, 1) for i in range(n_span)}
    if edge == "curve_end":
        return {(i, n_curve - 2) for i in range(n_span)}
    raise ValueError("Invalid patch edge.")


def _add_interior_correction(
    points: Any,
    edge: str,
    correction: Any,
    xp: Any,
) -> Any:
    """Add a boundary-normal correction to the nearest interior row/column."""
    if hasattr(points, "at"):
        if edge == "span_start":
            return points.at[1, :, :].add(correction)
        if edge == "span_end":
            return points.at[-2, :, :].add(correction)
        if edge == "curve_start":
            return points.at[:, 1, :].add(correction)
        if edge == "curve_end":
            return points.at[:, -2, :].add(correction)
    output = xp.array(points)
    if edge == "span_start":
        output[1, :, :] = output[1, :, :] + correction
    elif edge == "span_end":
        output[-2, :, :] = output[-2, :, :] + correction
    elif edge == "curve_start":
        output[:, 1, :] = output[:, 1, :] + correction
    elif edge == "curve_end":
        output[:, -2, :] = output[:, -2, :] + correction
    else:
        raise ValueError("Invalid patch edge.")
    return output


def constrain_aircraft_seam_tangents(
    points: Mapping[str, Any],
    geometry: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    *,
    xp: Any | None = None,
) -> dict[str, Any]:
    """Project first transverse derivatives to match across C1-required seams.

    The boundary nodes are not moved. For each seam sample, the two scaled
    cross-seam derivatives are averaged, then the nearest interior row/column
    on each patch is adjusted so the boundary finite-difference derivative
    equals that common target. The operation uses fixed three-point stencils
    and is differentiable with JAX.

    Call after constrain_aircraft_seams so C0 position closure is already
    satisfied. Topology-only seams marked c1_required=False are ignored.
    """
    if not isinstance(points, Mapping):
        raise TypeError("points must map patch IDs to point arrays.")
    if not isinstance(geometry, AircraftGeometry):
        raise TypeError("geometry must be an AircraftGeometry.")
    if set(points) != set(geometry.patch_ids):
        raise ValueError("points must contain exactly one array for every geometry patch.")
    if xp is None:
        xp = np

    c1_seams = {
        seam_id: seam for seam_id, seam in seams.items()
        if isinstance(seam, PatchSeam) and seam.c1_required
    }
    if not c1_seams:
        raise ValueError("At least one seam must have c1_required=True.")
    validated = _validated_seams(
        geometry, c1_seams, reject_shared_nodes=True
    )

    output: dict[str, Any] = {}
    for patch_id in geometry.patch_ids:
        array = xp.asarray(points[patch_id])
        if not np.issubdtype(array.dtype, np.floating):
            array = array.astype(float)
        expected_shape = geometry.patches[patch_id].surface.points.shape
        if array.shape != expected_shape:
            raise ValueError(
                f"Point array for patch {patch_id!r} must have shape "
                f"{expected_shape}; received {array.shape}."
            )
        output[patch_id] = array

    # Two seam projections cannot independently prescribe the same interior
    # node. Reject such corner interactions instead of making the result
    # dependent on seam iteration order.
    touched: dict[str, set[tuple[int, int]]] = {}
    for seam in validated:
        for patch_id, edge in (
            (seam.patch_a, seam.edge_a),
            (seam.patch_b, seam.edge_b),
        ):
            shape = geometry.patches[patch_id].surface.points.shape
            nodes = _interior_adjustment_nodes(shape, edge)
            previous = touched.setdefault(patch_id, set())
            if previous.intersection(nodes):
                raise ValueError(
                    f"C1 seam {seam.seam_id!r} shares adjustable interior nodes "
                    f"with another C1 seam on patch {patch_id!r}; combine or "
                    "reparameterize the constraints."
                )
            previous.update(nodes)

    for seam in validated:
        along_a, along_b, cross_a, cross_b = _seam_derivative_pairs(
            output, geometry, seam, xp
        )
        del along_a, along_b
        target = 0.5 * (cross_a + cross_b)

        sign_a = _edge_end_sign(seam.edge_a)
        sign_b = _edge_start_sign(seam.edge_b)
        raw_a = cross_a * seam.transverse_scale_a / sign_a
        raw_b = cross_b * seam.transverse_scale_b / sign_b
        desired_a = target * seam.transverse_scale_a / sign_a
        desired_b = target * seam.transverse_scale_b / sign_b

        surface_a = geometry.patches[seam.patch_a].surface
        surface_b = geometry.patches[seam.patch_b].surface
        grid_a = (
            surface_a.span_eta if seam.edge_a.startswith("span_")
            else surface_a.curve_eta
        )
        grid_b = (
            surface_b.span_eta if seam.edge_b.startswith("span_")
            else surface_b.curve_eta
        )
        weight_a = _boundary_nearest_derivative_weight(grid_a, seam.edge_a)
        weight_b = _boundary_nearest_derivative_weight(grid_b, seam.edge_b)

        correction_a = (desired_a - raw_a) / weight_a
        correction_b = (desired_b - raw_b) / weight_b
        if seam.reverse_b:
            correction_b = correction_b[::-1, :]

        output[seam.patch_a] = _add_interior_correction(
            output[seam.patch_a], seam.edge_a, correction_a, xp
        )
        output[seam.patch_b] = _add_interior_correction(
            output[seam.patch_b], seam.edge_b, correction_b, xp
        )
    return output


def c1_constrained_morph_points(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    alpha: Any,
    *,
    xp: Any | None = None,
) -> dict[str, Any]:
    """Morph two layouts, then project positional and first-derivative seams."""
    assert_compatible_aircraft_geometries(aircraft_a, aircraft_b)
    if xp is None:
        xp = np
    morphed = morph_aircraft_points(aircraft_a, aircraft_b, alpha, xp=xp)
    c0_constrained = constrain_aircraft_seams(
        morphed, aircraft_a, seams, xp=xp
    )
    return constrain_aircraft_seam_tangents(
        c0_constrained, aircraft_a, seams, xp=xp
    )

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
