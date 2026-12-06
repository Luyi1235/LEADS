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
from .tangents import aircraft_seam_tangent_residuals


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


@dataclass(frozen=True)
class SeamTangentProjectionMetrics:
    """Correction and residual summary for one projected C1 seam."""

    seam_id: str
    maximum_mismatch_before: float
    rms_mismatch_before: float
    maximum_mismatch_after: float
    rms_mismatch_after: float
    maximum_interior_point_correction: float
    rms_interior_point_correction: float
    sample_count: int


def _edge_layer_index(edge: str, layer: int) -> tuple[Any, Any, Any]:
    if edge == "span_start":
        return (layer, slice(None), slice(None))
    if edge == "span_end":
        return (-1 - layer, slice(None), slice(None))
    if edge == "curve_start":
        return (slice(None), layer, slice(None))
    if edge == "curve_end":
        return (slice(None), -1 - layer, slice(None))
    raise ValueError("Invalid patch seam edge.")


def _edge_layer_points(points: Any, edge: str, layer: int) -> Any:
    if edge in ("span_start", "span_end"):
        return points[layer if edge == "span_start" else -1 - layer, :, :]
    if edge in ("curve_start", "curve_end"):
        return points[:, layer if edge == "curve_start" else -1 - layer, :]
    raise ValueError("Invalid patch seam edge.")


def _replace_edge_layer(
    points: Any,
    edge: str,
    layer: int,
    values: Any,
    xp: Any,
) -> Any:
    index = _edge_layer_index(edge, layer)
    if hasattr(points, "at"):
        return points.at[index].set(values)
    output = xp.array(points)
    output[index] = values
    return output


def _edge_boundary_node_indices(
    shape: tuple[int, ...],
    edge: str,
) -> set[tuple[int, int]]:
    n_span, n_curve = shape[:2]
    if edge == "span_start":
        return {(0, j) for j in range(n_curve)}
    if edge == "span_end":
        return {(n_span - 1, j) for j in range(n_curve)}
    if edge == "curve_start":
        return {(i, 0) for i in range(n_span)}
    if edge == "curve_end":
        return {(i, n_curve - 1) for i in range(n_span)}
    raise ValueError("Invalid patch seam edge.")


def _edge_layer_node_indices(
    shape: tuple[int, ...],
    edge: str,
    layer: int,
) -> set[tuple[int, int]]:
    n_span, n_curve = shape[:2]
    if edge == "span_start":
        return {(layer, j) for j in range(n_curve)}
    if edge == "span_end":
        return {(n_span - 1 - layer, j) for j in range(n_curve)}
    if edge == "curve_start":
        return {(i, layer) for i in range(n_span)}
    if edge == "curve_end":
        return {(i, n_curve - 1 - layer) for i in range(n_span)}
    raise ValueError("Invalid patch seam edge.")


def _inward_stencil_coefficients(
    surface: Any,
    edge: str,
) -> tuple[float, float, float]:
    if edge in ("span_start", "span_end"):
        parameter = surface.span_eta
    elif edge in ("curve_start", "curve_end"):
        parameter = surface.curve_eta
    else:
        raise ValueError("Invalid patch seam edge.")
    if parameter.size < 3:
        raise ValueError(
            "C1 seam projection requires at least three transverse stations."
        )
    if edge in ("span_start", "curve_start"):
        h1 = float(parameter[1] - parameter[0])
        h2 = float(parameter[2] - parameter[1])
    else:
        h1 = float(parameter[-1] - parameter[-2])
        h2 = float(parameter[-2] - parameter[-3])
    c0 = -(2.0 * h1 + h2) / (h1 * (h1 + h2))
    c1 = (h1 + h2) / (h1 * h2)
    c2 = -h1 / (h2 * (h1 + h2))
    return c0, c1, c2


def project_aircraft_seam_tangents(
    points: Mapping[str, Any],
    geometry: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    *,
    xp: Any | None = None,
    transverse_scales: Mapping[str, tuple[Any, Any]] | None = None,
) -> dict[str, Any]:
    """Project declared patch joins onto discrete C1 tangent compatibility.

    Positional seam closure is applied first. For each c1_required seam, the
    three-point inward derivative residual is then removed by the minimum
    Euclidean-norm correction to the first and second interior layers on both
    patches. The projection is array-only and JAX-compatible.

    The result satisfies the selected discrete derivative stencil at seam
    nodes; it is not a proof of continuous C1 smoothness. It can alter the
    local camber geometry, so inspect seam_tangent_projection_metrics before
    accepting it. Overlapping two-layer correction bands are rejected rather
    than silently applying order-dependent updates.
    """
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
    output = constrain_aircraft_seams(
        points, geometry, seams, xp=xp
    )
    validated = _validated_seams(geometry, seams)

    declared_boundaries: dict[str, set[tuple[int, int]]] = {}
    for seam in validated:
        for patch_id, edge in (
            (seam.patch_a, seam.edge_a),
            (seam.patch_b, seam.edge_b),
        ):
            declared_boundaries.setdefault(patch_id, set()).update(
                _edge_boundary_node_indices(
                    geometry.patches[patch_id].surface.points.shape, edge
                )
            )

    touched_bands: dict[str, set[tuple[int, int]]] = {}
    for seam in validated:
        if not seam.c1_required:
            continue
        for patch_id, edge in (
            (seam.patch_a, seam.edge_a),
            (seam.patch_b, seam.edge_b),
        ):
            surface = geometry.patches[patch_id].surface
            if edge in ("span_start", "span_end"):
                transverse_count = surface.points.shape[0]
            else:
                transverse_count = surface.points.shape[1]
            if transverse_count < 4:
                raise ValueError(
                    f"Patch {patch_id!r} needs at least four stations normal "
                    f"to seam {seam.seam_id!r} for a two-layer C1 projection."
                )
            nodes = (
                _edge_layer_node_indices(surface.points.shape, edge, 1)
                | _edge_layer_node_indices(surface.points.shape, edge, 2)
            )
            if declared_boundaries.get(patch_id, set()).intersection(nodes):
                raise ValueError(
                    f"C1 seam {seam.seam_id!r} correction band intersects "
                    f"another declared seam boundary on patch {patch_id!r}."
                )
            previous = touched_bands.setdefault(patch_id, set())
            if previous.intersection(nodes):
                raise ValueError(
                    f"C1 seam {seam.seam_id!r} has overlapping two-layer "
                    f"correction bands on patch {patch_id!r}."
                )
            previous.update(nodes)

    for seam in validated:
        if not seam.c1_required:
            continue
        surface_a = geometry.patches[seam.patch_a].surface
        surface_b = geometry.patches[seam.patch_b].surface
        c0a, c1a, c2a = _inward_stencil_coefficients(
            surface_a, seam.edge_a
        )
        c0b, c1b, c2b = _inward_stencil_coefficients(
            surface_b, seam.edge_b
        )

        boundary_a = _edge_layer_points(output[seam.patch_a], seam.edge_a, 0)
        first_a = _edge_layer_points(output[seam.patch_a], seam.edge_a, 1)
        second_a = _edge_layer_points(output[seam.patch_a], seam.edge_a, 2)
        boundary_b = _edge_layer_points(output[seam.patch_b], seam.edge_b, 0)
        first_b = _edge_layer_points(output[seam.patch_b], seam.edge_b, 1)
        second_b = _edge_layer_points(output[seam.patch_b], seam.edge_b, 2)
        if seam.reverse_b:
            boundary_b = boundary_b[::-1, :]
            first_b = first_b[::-1, :]
            second_b = second_b[::-1, :]

        scale_pair = (
            transverse_scales[seam.seam_id]
            if transverse_scales is not None and seam.seam_id in transverse_scales
            else (seam.transverse_scale_a, seam.transverse_scale_b)
        )
        if not isinstance(scale_pair, (tuple, list)) or len(scale_pair) != 2:
            raise ValueError(
                f"transverse_scales[{seam.seam_id!r}] must be a (scale_a, scale_b) pair."
            )
        scale_a, scale_b = scale_pair
        derivative_a = scale_a * (
            c0a * boundary_a + c1a * first_a + c2a * second_a
        )
        derivative_b = scale_b * (
            c0b * boundary_b + c1b * first_b + c2b * second_b
        )
        residual = derivative_a + derivative_b

        weight_a1 = scale_a * c1a
        weight_a2 = scale_a * c2a
        weight_b1 = scale_b * c1b
        weight_b2 = scale_b * c2b
        denominator = (
            weight_a1 * weight_a1
            + weight_a2 * weight_a2
            + weight_b1 * weight_b1
            + weight_b2 * weight_b2
        )
        delta_a1 = -(weight_a1 / denominator) * residual
        delta_a2 = -(weight_a2 / denominator) * residual
        delta_b1 = -(weight_b1 / denominator) * residual
        delta_b2 = -(weight_b2 / denominator) * residual

        output[seam.patch_a] = _replace_edge_layer(
            output[seam.patch_a],
            seam.edge_a,
            1,
            first_a + delta_a1,
            xp,
        )
        output[seam.patch_a] = _replace_edge_layer(
            output[seam.patch_a],
            seam.edge_a,
            2,
            second_a + delta_a2,
            xp,
        )
        if seam.reverse_b:
            first_b_new = (first_b + delta_b1)[::-1, :]
            second_b_new = (second_b + delta_b2)[::-1, :]
        else:
            first_b_new = first_b + delta_b1
            second_b_new = second_b + delta_b2
        output[seam.patch_b] = _replace_edge_layer(
            output[seam.patch_b],
            seam.edge_b,
            1,
            first_b_new,
            xp,
        )
        output[seam.patch_b] = _replace_edge_layer(
            output[seam.patch_b],
            seam.edge_b,
            2,
            second_b_new,
            xp,
        )
    return output


def seam_c1_constrained_morph_points(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    alpha: Any,
    *,
    xp: Any | None = None,
    transverse_scales: Mapping[str, tuple[Any, Any]] | None = None,
) -> dict[str, Any]:
    """Morph aligned patches, then project positional and required C1 seams."""
    assert_compatible_aircraft_geometries(aircraft_a, aircraft_b)
    morphed = morph_aircraft_points(
        aircraft_a, aircraft_b, alpha, xp=xp
    )
    return project_aircraft_seam_tangents(
        morphed,
        aircraft_a,
        seams,
        xp=xp,
        transverse_scales=transverse_scales,
    )


def seam_tangent_projection_metrics(
    points: Mapping[str, Any],
    projected_points: Mapping[str, Any],
    geometry: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    *,
    transverse_scales: Mapping[str, tuple[Any, Any]] | None = None,
) -> dict[str, SeamTangentProjectionMetrics]:
    """Measure C1 residual reduction and interior-node displacement.

    This host-side report excludes the positional boundary correction and
    measures only the first/second interior layers changed by the C1
    projection. Use seam_constraint_correction_metrics separately for C0.
    """
    before = aircraft_seam_tangent_residuals(
        points, geometry, seams, xp=np,
        transverse_scales=transverse_scales,
    )
    after = aircraft_seam_tangent_residuals(
        projected_points, geometry, seams, xp=np,
        transverse_scales=transverse_scales,
    )
    report: dict[str, SeamTangentProjectionMetrics] = {}
    for seam_id in sorted(before):
        seam = seams[seam_id]
        correction_vectors: list[np.ndarray] = []
        for patch_id, edge in (
            (seam.patch_a, seam.edge_a),
            (seam.patch_b, seam.edge_b),
        ):
            for layer in (1, 2):
                original = np.asarray(
                    _edge_layer_points(points[patch_id], edge, layer),
                    dtype=float,
                )
                corrected = np.asarray(
                    _edge_layer_points(projected_points[patch_id], edge, layer),
                    dtype=float,
                )
                if patch_id == seam.patch_b and seam.reverse_b:
                    original = original[::-1, :]
                    corrected = corrected[::-1, :]
                correction_vectors.append(corrected - original)
        correction_norms = np.concatenate(
            [
                np.linalg.norm(values, axis=1)
                for values in correction_vectors
            ]
        )
        before_norm = np.linalg.norm(np.asarray(before[seam_id]), axis=1)
        after_norm = np.linalg.norm(np.asarray(after[seam_id]), axis=1)
        report[seam_id] = SeamTangentProjectionMetrics(
            seam_id=seam_id,
            maximum_mismatch_before=float(np.max(before_norm)),
            rms_mismatch_before=float(
                np.sqrt(np.mean(before_norm * before_norm))
            ),
            maximum_mismatch_after=float(np.max(after_norm)),
            rms_mismatch_after=float(
                np.sqrt(np.mean(after_norm * after_norm))
            ),
            maximum_interior_point_correction=float(
                np.max(correction_norms)
            ),
            rms_interior_point_correction=float(
                np.sqrt(np.mean(correction_norms * correction_norms))
            ),
            sample_count=int(before_norm.size),
        )
    return report
