"""Differentiable projection of adjacent patch boundaries onto shared seams.

The projection is a fixed-topology, array-only operation. Static aircraft and
seam metadata are validated on the host; point updates use the supplied array
namespace and remain compatible with JAX transformations.
"""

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
from .quality import PatchSeam


@dataclass(frozen=True)
class SeamCorrectionMetrics:
    """Endpoint gap and equal-weight projection displacement for one seam."""

    seam_id: str
    maximum_gap_before: float
    rms_gap_before: float
    maximum_point_correction: float
    rms_point_correction: float
    sample_count: int


def _edge_parameter(surface: Any, edge: str) -> np.ndarray:
    if edge in ("span_start", "span_end"):
        return surface.curve_eta
    if edge in ("curve_start", "curve_end"):
        return surface.span_eta
    raise ValueError(
        "edge must be span_start, span_end, curve_start or curve_end."
    )


def _edge_points(points: Any, edge: str) -> Any:
    if edge == "span_start":
        return points[0, :, :]
    if edge == "span_end":
        return points[-1, :, :]
    if edge == "curve_start":
        return points[:, 0, :]
    if edge == "curve_end":
        return points[:, -1, :]
    raise ValueError(
        "edge must be span_start, span_end, curve_start or curve_end."
    )


def _edge_index(edge: str) -> tuple[Any, Any, Any]:
    if edge == "span_start":
        return (0, slice(None), slice(None))
    if edge == "span_end":
        return (-1, slice(None), slice(None))
    if edge == "curve_start":
        return (slice(None), 0, slice(None))
    if edge == "curve_end":
        return (slice(None), -1, slice(None))
    raise ValueError(
        "edge must be span_start, span_end, curve_start or curve_end."
    )


def _replace_edge(points: Any, edge: str, values: Any, xp: Any) -> Any:
    index = _edge_index(edge)
    if hasattr(points, "at"):
        return points.at[index].set(values)
    output = xp.array(points)
    output[index] = values
    return output


def _edge_node_indices(shape: tuple[int, ...], edge: str) -> set[tuple[int, int]]:
    n_span, n_curve = shape[:2]
    if edge == "span_start":
        return {(0, j) for j in range(n_curve)}
    if edge == "span_end":
        return {(n_span - 1, j) for j in range(n_curve)}
    if edge == "curve_start":
        return {(i, 0) for i in range(n_span)}
    if edge == "curve_end":
        return {(i, n_curve - 1) for i in range(n_span)}
    raise ValueError(
        "edge must be span_start, span_end, curve_start or curve_end."
    )


def _validated_seams(
    geometry: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    *,
    reject_shared_nodes: bool = True,
) -> list[PatchSeam]:
    if not isinstance(geometry, AircraftGeometry):
        raise TypeError("geometry must be an AircraftGeometry.")
    if not isinstance(seams, Mapping) or not seams:
        raise ValueError("seams must be a non-empty mapping.")

    validated: list[PatchSeam] = []
    touched_nodes: dict[str, set[tuple[int, int]]] = {}
    for seam_id in sorted(seams):
        seam = seams[seam_id]
        if not isinstance(seam, PatchSeam):
            raise TypeError(f"Seam {seam_id!r} must be a PatchSeam.")
        if seam_id != seam.seam_id:
            raise ValueError(
                f"Seam mapping key {seam_id!r} does not match seam ID "
                f"{seam.seam_id!r}."
            )
        for patch_id in (seam.patch_a, seam.patch_b):
            if patch_id not in geometry.patches:
                raise KeyError(
                    f"Seam {seam_id!r} references missing patch {patch_id!r}."
                )

        surface_a = geometry.patches[seam.patch_a].surface
        surface_b = geometry.patches[seam.patch_b].surface
        parameter_a = _edge_parameter(surface_a, seam.edge_a)
        parameter_b = _edge_parameter(surface_b, seam.edge_b)
        if seam.reverse_b:
            parameter_b = 1.0 - parameter_b[::-1]
        if parameter_a.shape != parameter_b.shape or not np.allclose(
            parameter_a, parameter_b, rtol=0.0, atol=1.0e-10
        ):
            raise ValueError(
                f"Seam {seam_id!r} must have matching edge parameter grids. "
                "Resample the adjacent patches to a shared boundary grid first."
            )

        for patch_id, edge in (
            (seam.patch_a, seam.edge_a),
            (seam.patch_b, seam.edge_b),
        ):
            surface = geometry.patches[patch_id].surface
            nodes = _edge_node_indices(surface.points.shape, edge)
            if reject_shared_nodes:
                previous = touched_nodes.setdefault(patch_id, set())
                if previous.intersection(nodes):
                    raise ValueError(
                        f"Seam {seam_id!r} has shared boundary nodes with another "
                        f"constraint on patch {patch_id!r}; combine the constraints "
                        "or resolve the shared corner explicitly."
                    )
                previous.update(nodes)
        validated.append(seam)
    return validated


def seam_constraint_correction_metrics(
    aircraft: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
) -> dict[str, SeamCorrectionMetrics]:
    """Quantify how far endpoint seam nodes move under equal-weight closure.

    The projection places both corresponding boundary nodes at their
    arithmetic midpoint. Therefore each side moves by half the original
    pointwise gap. This host-side report makes endpoint geometry changes
    explicit before applying a seam-constrained morph.
    """
    validated = _validated_seams(
        aircraft, seams, reject_shared_nodes=False
    )
    report: dict[str, SeamCorrectionMetrics] = {}
    for seam in validated:
        points_a = _edge_points(
            aircraft.patches[seam.patch_a].surface.points, seam.edge_a
        )
        points_b = _edge_points(
            aircraft.patches[seam.patch_b].surface.points, seam.edge_b
        )
        if seam.reverse_b:
            points_b = points_b[::-1, :]
        gaps = np.linalg.norm(points_a - points_b, axis=1)
        maximum_gap = float(np.max(gaps))
        rms_gap = float(np.sqrt(np.mean(gaps * gaps)))
        report[seam.seam_id] = SeamCorrectionMetrics(
            seam_id=seam.seam_id,
            maximum_gap_before=maximum_gap,
            rms_gap_before=rms_gap,
            maximum_point_correction=0.5 * maximum_gap,
            rms_point_correction=0.5 * rms_gap,
            sample_count=int(gaps.size),
        )
    return report


def constrain_aircraft_seams(
    points: Mapping[str, Any],
    geometry: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    *,
    xp: Any | None = None,
) -> dict[str, Any]:
    """Project each declared pair of patch edges onto their shared midpoint.

    The two edge parameter grids must match exactly (within 1e-10), including
    after applying reverse_b. This deliberate restriction ensures the two
    stored boundary polylines become node-for-node identical; it avoids
    claiming exact closure after an approximate resampling operation.

    The operation is differentiable with JAX when xp=jax.numpy is supplied.
    It returns new point arrays and does not mutate the input mapping.
    """
    if not isinstance(points, Mapping):
        raise TypeError("points must map patch IDs to point arrays.")
    if not isinstance(geometry, AircraftGeometry):
        raise TypeError("geometry must be an AircraftGeometry.")
    if set(points) != set(geometry.patch_ids):
        raise ValueError("points must contain exactly one array for every geometry patch.")
    if xp is None:
        xp = np

    validated = _validated_seams(geometry, seams)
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

    for seam in validated:
        edge_a = _edge_points(output[seam.patch_a], seam.edge_a)
        edge_b = _edge_points(output[seam.patch_b], seam.edge_b)
        if seam.reverse_b:
            edge_b = edge_b[::-1, :]
        shared_edge = 0.5 * (edge_a + edge_b)

        output[seam.patch_a] = _replace_edge(
            output[seam.patch_a], seam.edge_a, shared_edge, xp
        )
        edge_b_target = shared_edge[::-1, :] if seam.reverse_b else shared_edge
        output[seam.patch_b] = _replace_edge(
            output[seam.patch_b], seam.edge_b, edge_b_target, xp
        )
    return output


def seam_constrained_morph_points(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    alpha: Any,
    *,
    xp: Any | None = None,
) -> dict[str, Any]:
    """Linearly morph aligned patches, then enforce their declared seams.

    If either endpoint has an open seam, its boundary nodes are moved to the
    arithmetic midpoint at alpha=0 or alpha=1. Exact endpoint preservation
    and exact seam closure are simultaneously possible only when both input
    endpoints are already closed. Use seam_constraint_correction_metrics on
    each endpoint to quantify the required correction before optimization.

    This is an array-only operation suitable for jax.jit/jax.grad with
    xp=jax.numpy. Enforce alpha bounds outside the JAX trace.
    """
    assert_compatible_aircraft_geometries(aircraft_a, aircraft_b)
    morphed = morph_aircraft_points(aircraft_a, aircraft_b, alpha, xp=xp)
    return constrain_aircraft_seams(
        morphed,
        aircraft_a,
        seams,
        xp=xp,
    )



def aircraft_seam_residuals(
    points: Mapping[str, Any],
    geometry: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    *,
    xp: Any | None = None,
) -> dict[str, Any]:
    """Return oriented pointwise seam-gap vectors without modifying geometry.

    Residuals have shape (n_boundary_nodes, 3) and are defined as edge_a
    minus edge_b after applying reverse_b. Unlike the projection operation,
    multiple seam residuals may share patch corners; each declared seam
    contributes independently to an optimization penalty.
    """
    if not isinstance(points, Mapping):
        raise TypeError("points must map patch IDs to point arrays.")
    if not isinstance(geometry, AircraftGeometry):
        raise TypeError("geometry must be an AircraftGeometry.")
    if set(points) != set(geometry.patch_ids):
        raise ValueError("points must contain exactly one array for every geometry patch.")
    if xp is None:
        xp = np

    validated = _validated_seams(
        geometry, seams, reject_shared_nodes=False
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
    for seam in validated:
        edge_a = _edge_points(arrays[seam.patch_a], seam.edge_a)
        edge_b = _edge_points(arrays[seam.patch_b], seam.edge_b)
        if seam.reverse_b:
            edge_b = edge_b[::-1, :]
        residuals[seam.seam_id] = edge_a - edge_b
    return residuals


def seam_constraint_penalty(
    points: Mapping[str, Any],
    geometry: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    *,
    length_scale: float = 1.0,
    xp: Any | None = None,
) -> Any:
    """Return mean squared seam distance, nondimensionalized by length_scale.

    The penalty is the sum of squared Euclidean boundary-node gaps divided by
    the total number of boundary nodes and by length_scale**2. It is a scalar
    array expression, so gradients propagate through the point arrays when
    xp=jax.numpy is supplied. Choose length_scale in the same units as the
    geometry (for example, a representative aircraft length).
    """
    scale = float(length_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("length_scale must be finite and strictly positive.")
    if xp is None:
        xp = np
    residuals = aircraft_seam_residuals(
        points, geometry, seams, xp=xp
    )
    numerator = sum(
        xp.sum(residual * residual)
        for residual in residuals.values()
    )
    node_count = sum(residual.shape[0] for residual in residuals.values())
    return numerator / (node_count * scale * scale)


def morphed_aircraft_seam_penalty(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    alpha: Any,
    *,
    length_scale: float = 1.0,
    xp: Any | None = None,
) -> Any:
    """Evaluate the differentiable seam penalty on a linearly morphed aircraft."""
    assert_compatible_aircraft_geometries(aircraft_a, aircraft_b)
    points = morph_aircraft_points(
        aircraft_a, aircraft_b, alpha, xp=xp
    )
    return seam_constraint_penalty(
        points,
        aircraft_a,
        seams,
        length_scale=length_scale,
        xp=xp,
    )
