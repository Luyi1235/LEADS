"""Cross-patch triangle intersection checks with declared seam contacts.

This is a host-side NumPy validation utility. Declared seam contacts are
allowed only when the computed triangle intersection is confined to the
declared seam polyline; coplanar area overlap is always reported.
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
from .constraints import _edge_points, _validated_seams
from .intersections import _triangle_intersects_triangle
from .quality import PatchSeam, assert_surface_quality
from .sections import SectionedSurface, validate_morph_parameter


@dataclass(frozen=True)
class CrossPatchIntersectionMetrics:
    """Intersection summary for a pair of distinct aircraft patches."""

    patch_a: str
    patch_b: str
    is_intersecting: bool
    panel_count_a: int
    panel_count_b: int
    candidate_panel_pair_count: int
    tested_triangle_pair_count: int
    intersection_count: int
    seam_contact_count: int
    intersecting_panel_pairs: tuple[
        tuple[tuple[int, int], tuple[int, int]], ...
    ]
    truncated: bool
    tolerance: float


@dataclass(frozen=True)
class _TriangleContact:
    dimension: int
    points: np.ndarray


def _surface_panels(surface: SectionedSurface):
    assert_surface_quality(surface)
    points = surface.points
    p00 = points[:-1, :-1, :]
    p10 = points[1:, :-1, :]
    p11 = points[1:, 1:, :]
    p01 = points[:-1, 1:, :]
    triangles = np.stack(
        (
            np.stack((p00, p10, p11), axis=-2),
            np.stack((p00, p11, p01), axis=-2),
        ),
        axis=-3,
    )
    n_span, n_curve = triangles.shape[:2]
    panel_count = n_span * n_curve
    triangles = triangles.reshape(panel_count, 2, 3, 3)
    quads = np.stack((p00, p10, p11, p01), axis=-2).reshape(
        panel_count, 4, 3
    )
    panel_min = np.min(quads, axis=1)
    panel_max = np.max(quads, axis=1)
    return triangles, panel_min, panel_max, n_curve


def _unique_points(points: list[np.ndarray], tolerance: float) -> np.ndarray:
    unique: list[np.ndarray] = []
    for point in points:
        if not any(np.linalg.norm(point - previous) <= tolerance for previous in unique):
            unique.append(np.asarray(point, dtype=float))
    if not unique:
        return np.empty((0, 3), dtype=float)
    return np.stack(unique, axis=0)


def _point_in_triangle(
    point: np.ndarray,
    triangle: np.ndarray,
    tolerance: float,
) -> bool:
    a, b, c = triangle
    v0 = b - a
    v1 = c - a
    v2 = point - a
    d00 = float(np.dot(v0, v0))
    d01 = float(np.dot(v0, v1))
    d11 = float(np.dot(v1, v1))
    d20 = float(np.dot(v2, v0))
    d21 = float(np.dot(v2, v1))
    denominator = d00 * d11 - d01 * d01
    if abs(denominator) <= np.finfo(float).tiny:
        return False
    u = (d11 * d20 - d01 * d21) / denominator
    v = (d00 * d21 - d01 * d20) / denominator
    scale = max(np.sqrt(d00), np.sqrt(d11), 1.0)
    bary_tolerance = tolerance / scale
    normal = np.cross(v0, v1)
    plane_distance = abs(float(np.dot(v2, normal))) / max(
        float(np.linalg.norm(normal)), np.finfo(float).tiny
    )
    return (
        plane_distance <= tolerance
        and u >= -bary_tolerance
        and v >= -bary_tolerance
        and u + v <= 1.0 + bary_tolerance
    )


def _polygon_area_2d(polygon: np.ndarray) -> float:
    if polygon.shape[0] < 3:
        return 0.0
    return 0.5 * float(
        np.sum(
            polygon[:, 0] * np.roll(polygon[:, 1], -1)
            - polygon[:, 1] * np.roll(polygon[:, 0], -1)
        )
    )


def _clip_polygon_to_triangle(
    subject: np.ndarray,
    clip_triangle: np.ndarray,
    tolerance: float,
) -> np.ndarray:
    polygon = [point.copy() for point in subject]
    orientation = 1.0 if _polygon_area_2d(clip_triangle) >= 0.0 else -1.0
    for index in range(3):
        edge_start = clip_triangle[index]
        edge_end = clip_triangle[(index + 1) % 3]
        edge = edge_end - edge_start
        if not polygon:
            break
        output: list[np.ndarray] = []
        previous = polygon[-1]
        previous_distance = orientation * (
            edge[0] * (previous[1] - edge_start[1])
            - edge[1] * (previous[0] - edge_start[0])
        )
        previous_inside = previous_distance >= -tolerance
        for current in polygon:
            current_distance = orientation * (
                edge[0] * (current[1] - edge_start[1])
                - edge[1] * (current[0] - edge_start[0])
            )
            current_inside = current_distance >= -tolerance
            if current_inside != previous_inside:
                denominator = previous_distance - current_distance
                if abs(denominator) > np.finfo(float).tiny:
                    fraction = previous_distance / denominator
                    output.append(previous + fraction * (current - previous))
            if current_inside:
                output.append(current)
            previous = current
            previous_distance = current_distance
            previous_inside = current_inside
        polygon = output
    if not polygon:
        return np.empty((0, 2), dtype=float)
    unique: list[np.ndarray] = []
    for point in polygon:
        if not any(np.linalg.norm(point - old) <= tolerance for old in unique):
            unique.append(point)
    return np.stack(unique, axis=0) if unique else np.empty((0, 2), dtype=float)


def _triangle_contact(
    triangle_a: np.ndarray,
    triangle_b: np.ndarray,
    tolerance: float,
) -> _TriangleContact | None:
    """Classify triangle contact as a point, segment, or coplanar area."""
    if not _triangle_intersects_triangle(triangle_a, triangle_b, tolerance):
        return None

    edge_a = triangle_a[1] - triangle_a[0]
    normal_a = np.cross(edge_a, triangle_a[2] - triangle_a[0])
    normal_b = np.cross(
        triangle_b[1] - triangle_b[0],
        triangle_b[2] - triangle_b[0],
    )
    norm_a = float(np.linalg.norm(normal_a))
    norm_b = float(np.linalg.norm(normal_b))
    unit_a = normal_a / norm_a
    unit_b = normal_b / norm_b
    parallel = float(np.linalg.norm(np.cross(unit_a, unit_b))) <= 1.0e-10
    plane_distances = (triangle_b - triangle_a[0]) @ unit_a
    coplanar = parallel and float(np.max(np.abs(plane_distances))) <= tolerance

    if coplanar:
        origin = triangle_a[0]
        basis_u = edge_a / max(float(np.linalg.norm(edge_a)), np.finfo(float).tiny)
        basis_v = np.cross(unit_a, basis_u)

        def project(points):
            relative = points - origin
            return np.stack(
                (relative @ basis_u, relative @ basis_v), axis=-1
            )

        projected_a = project(triangle_a)
        projected_b = project(triangle_b)
        scale = max(
            float(np.max(np.linalg.norm(triangle_a - origin, axis=-1))),
            float(np.max(np.linalg.norm(triangle_b - origin, axis=-1))),
            1.0,
        )
        polygon = _clip_polygon_to_triangle(
            projected_a, projected_b, tolerance * scale
        )
        if polygon.shape[0] == 0:
            return None
        area = abs(_polygon_area_2d(polygon))
        if area > tolerance * scale:
            points = (
                origin[None, :]
                + polygon[:, 0:1] * basis_u[None, :]
                + polygon[:, 1:2] * basis_v[None, :]
            )
            return _TriangleContact(2, points)
        points = (
            origin[None, :]
            + polygon[:, 0:1] * basis_u[None, :]
            + polygon[:, 1:2] * basis_v[None, :]
        )
        unique = _unique_points(list(points), tolerance)
        if unique.shape[0] == 0:
            return None
        return _TriangleContact(1 if unique.shape[0] > 1 else 0, unique)

    intersection_points: list[np.ndarray] = []

    def add_plane_crossings(source, target, target_normal):
        signed = (source - target[0]) @ target_normal
        for vertex, distance in zip(source, signed):
            if abs(float(distance)) <= tolerance and _point_in_triangle(
                vertex, target, tolerance
            ):
                intersection_points.append(vertex)
        for index in range(3):
            first = source[index]
            second = source[(index + 1) % 3]
            d_first = float(signed[index])
            d_second = float(signed[(index + 1) % 3])
            if d_first * d_second < 0.0:
                fraction = d_first / (d_first - d_second)
                point = first + fraction * (second - first)
                if _point_in_triangle(point, target, tolerance):
                    intersection_points.append(point)

    add_plane_crossings(triangle_a, triangle_b, unit_b)
    add_plane_crossings(triangle_b, triangle_a, unit_a)
    unique = _unique_points(intersection_points, tolerance)
    if unique.shape[0] == 0:
        return None
    return _TriangleContact(1 if unique.shape[0] > 1 else 0, unique)


def _point_segment_distance(
    point: np.ndarray,
    segment_start: np.ndarray,
    segment_end: np.ndarray,
) -> float:
    direction = segment_end - segment_start
    denominator = float(np.dot(direction, direction))
    if denominator <= np.finfo(float).tiny:
        return float(np.linalg.norm(point - segment_start))
    fraction = float(np.dot(point - segment_start, direction) / denominator)
    fraction = min(1.0, max(0.0, fraction))
    projection = segment_start + fraction * direction
    return float(np.linalg.norm(point - projection))


def _is_declared_seam_contact(
    contact: _TriangleContact,
    seam_nodes: np.ndarray,
    seam_segments: np.ndarray,
    tolerance: float,
) -> bool:
    if contact.dimension == 2 or seam_nodes.size == 0:
        return False
    if contact.dimension == 0:
        return any(
            np.min(np.linalg.norm(seam_nodes - point[None, :], axis=1)) <= tolerance
            for point in contact.points
        )
    for segment in seam_segments:
        if all(
            _point_segment_distance(point, segment[0], segment[1]) <= tolerance
            for point in contact.points
        ):
            return True
    return False


def _seams_for_pair(
    aircraft: AircraftGeometry,
    seams: Mapping[str, PatchSeam] | None,
    patch_a: str,
    patch_b: str,
):
    if not seams:
        return []
    validated = _validated_seams(
        aircraft, seams, reject_shared_nodes=False
    )
    return [
        seam for seam in validated
        if {seam.patch_a, seam.patch_b} == {patch_a, patch_b}
    ]


def cross_patch_intersection_metrics(
    aircraft: AircraftGeometry,
    patch_a: str,
    patch_b: str,
    *,
    seams: Mapping[str, PatchSeam] | None = None,
    relative_tolerance: float = 1.0e-10,
    max_reported_pairs: int = 100,
) -> CrossPatchIntersectionMetrics:
    """Check two distinct patches, exempting contact confined to declared seams."""
    if not isinstance(aircraft, AircraftGeometry):
        raise TypeError("aircraft must be an AircraftGeometry.")
    if patch_a == patch_b:
        raise ValueError("Cross-patch checks require two distinct patch IDs.")
    if patch_a not in aircraft.patches or patch_b not in aircraft.patches:
        raise KeyError("Both patch IDs must exist in the aircraft geometry.")
    tolerance_fraction = float(relative_tolerance)
    if not np.isfinite(tolerance_fraction) or tolerance_fraction < 0.0:
        raise ValueError("relative_tolerance must be finite and non-negative.")
    if (
        isinstance(max_reported_pairs, bool)
        or int(max_reported_pairs) != max_reported_pairs
        or max_reported_pairs < 0
    ):
        raise ValueError("max_reported_pairs must be a non-negative integer.")

    surface_a = aircraft.patches[patch_a].surface
    surface_b = aircraft.patches[patch_b].surface
    triangles_a, minimum_a, maximum_a, n_curve_a = _surface_panels(surface_a)
    triangles_b, minimum_b, maximum_b, n_curve_b = _surface_panels(surface_b)
    combined = np.concatenate(
        (surface_a.points.reshape(-1, 3), surface_b.points.reshape(-1, 3)),
        axis=0,
    )
    scale = float(np.linalg.norm(np.ptp(combined, axis=0)))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("Combined patch bounding-box scale must be positive and finite.")
    tolerance = tolerance_fraction * scale

    pair_seams = _seams_for_pair(aircraft, seams, patch_a, patch_b)
    seam_nodes_list: list[np.ndarray] = []
    seam_segments_list: list[np.ndarray] = []
    for seam in pair_seams:
        if seam.patch_a == patch_a:
            edge_points = _edge_points(surface_a.points, seam.edge_a)
        else:
            edge_points = _edge_points(surface_b.points, seam.edge_a)
        seam_nodes_list.append(edge_points)
        if edge_points.shape[0] > 1:
            seam_segments_list.append(
                np.stack((edge_points[:-1], edge_points[1:]), axis=1)
            )
    seam_nodes = (
        np.concatenate(seam_nodes_list, axis=0)
        if seam_nodes_list else np.empty((0, 3), dtype=float)
    )
    seam_segments = (
        np.concatenate(seam_segments_list, axis=0)
        if seam_segments_list else np.empty((0, 2, 3), dtype=float)
    )

    candidate_count = 0
    tested_triangle_count = 0
    intersection_count = 0
    seam_contact_count = 0
    reported_pairs = []

    for index_a in range(triangles_a.shape[0]):
        overlap = np.all(
            maximum_a[index_a][None, :] + tolerance >= minimum_b, axis=1
        ) & np.all(
            maximum_b + tolerance >= minimum_a[index_a][None, :], axis=1
        )
        for index_b in np.flatnonzero(overlap):
            candidate_count += 1
            has_intersection = False
            has_seam_contact = False
            for triangle_a in triangles_a[index_a]:
                for triangle_b in triangles_b[int(index_b)]:
                    tested_triangle_count += 1
                    contact = _triangle_contact(
                        triangle_a, triangle_b, tolerance
                    )
                    if contact is None:
                        continue
                    if _is_declared_seam_contact(
                        contact, seam_nodes, seam_segments, tolerance
                    ):
                        has_seam_contact = True
                    else:
                        has_intersection = True
                        break
                if has_intersection:
                    break

            if has_intersection:
                intersection_count += 1
                if len(reported_pairs) < int(max_reported_pairs):
                    reported_pairs.append(
                        (
                            divmod(index_a, n_curve_a),
                            divmod(int(index_b), n_curve_b),
                        )
                    )
            elif has_seam_contact:
                seam_contact_count += 1

    return CrossPatchIntersectionMetrics(
        patch_a=patch_a,
        patch_b=patch_b,
        is_intersecting=intersection_count > 0,
        panel_count_a=int(triangles_a.shape[0]),
        panel_count_b=int(triangles_b.shape[0]),
        candidate_panel_pair_count=candidate_count,
        tested_triangle_pair_count=tested_triangle_count,
        intersection_count=intersection_count,
        seam_contact_count=seam_contact_count,
        intersecting_panel_pairs=tuple(reported_pairs),
        truncated=intersection_count > len(reported_pairs),
        tolerance=tolerance,
    )


def aircraft_cross_patch_intersection_metrics(
    aircraft: AircraftGeometry,
    *,
    seams: Mapping[str, PatchSeam] | None = None,
    relative_tolerance: float = 1.0e-10,
    max_reported_pairs: int = 100,
) -> dict[tuple[str, str], CrossPatchIntersectionMetrics]:
    """Check every unordered pair of distinct patches in an aircraft."""
    if not isinstance(aircraft, AircraftGeometry):
        raise TypeError("aircraft must be an AircraftGeometry.")
    report = {}
    for index, patch_a in enumerate(aircraft.patch_ids[:-1]):
        for patch_b in aircraft.patch_ids[index + 1:]:
            report[(patch_a, patch_b)] = cross_patch_intersection_metrics(
                aircraft,
                patch_a,
                patch_b,
                seams=seams,
                relative_tolerance=relative_tolerance,
                max_reported_pairs=max_reported_pairs,
            )
    return report


def assert_no_cross_patch_intersections(
    aircraft: AircraftGeometry,
    *,
    seams: Mapping[str, PatchSeam] | None = None,
    relative_tolerance: float = 1.0e-10,
    max_reported_pairs: int = 100,
) -> dict[tuple[str, str], CrossPatchIntersectionMetrics]:
    """Raise if any pair of distinct patches intersects away from its seam."""
    report = aircraft_cross_patch_intersection_metrics(
        aircraft,
        seams=seams,
        relative_tolerance=relative_tolerance,
        max_reported_pairs=max_reported_pairs,
    )
    invalid = {
        pair: metrics for pair, metrics in report.items()
        if metrics.is_intersecting
    }
    if invalid:
        details = "; ".join(
            f"{pair[0]} / {pair[1]}: {metrics.intersection_count} intersecting panel pairs"
            for pair, metrics in invalid.items()
        )
        raise ValueError(f"Aircraft contains cross-patch intersections: {details}.")
    return report


def morphed_aircraft_cross_patch_intersection_metrics(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    alpha: Any,
    *,
    seams: Mapping[str, PatchSeam] | None = None,
    relative_tolerance: float = 1.0e-10,
    max_reported_pairs: int = 100,
) -> dict[tuple[str, str], CrossPatchIntersectionMetrics]:
    """Check all distinct patch pairs at one host-side morph fraction."""
    assert_compatible_aircraft_geometries(aircraft_a, aircraft_b)
    value = validate_morph_parameter(alpha)
    point_arrays = morph_aircraft_points(
        aircraft_a, aircraft_b, value, xp=np
    )
    patches = {}
    for patch_id in aircraft_a.patch_ids:
        source = aircraft_a.patches[patch_id]
        patches[patch_id] = type(source)(
            patch_id=patch_id,
            role=source.role,
            surface=SectionedSurface(
                span_eta=source.surface.span_eta,
                curve_eta=source.surface.curve_eta,
                points=np.asarray(point_arrays[patch_id], dtype=float),
                name=f"{patch_id}_alpha_{value:g}",
            ),
            parent_id=source.parent_id,
        )
    geometry = AircraftGeometry(patches, name=f"morph_alpha_{value:g}")
    return aircraft_cross_patch_intersection_metrics(
        geometry,
        seams=seams,
        relative_tolerance=relative_tolerance,
        max_reported_pairs=max_reported_pairs,
    )


def assert_no_morphed_aircraft_cross_patch_intersections(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    alpha: Any,
    *,
    seams: Mapping[str, PatchSeam] | None = None,
    relative_tolerance: float = 1.0e-10,
    max_reported_pairs: int = 100,
) -> dict[tuple[str, str], CrossPatchIntersectionMetrics]:
    """Raise if any morphed pair of distinct patches intersects away from seams."""
    report = morphed_aircraft_cross_patch_intersection_metrics(
        aircraft_a,
        aircraft_b,
        alpha,
        seams=seams,
        relative_tolerance=relative_tolerance,
        max_reported_pairs=max_reported_pairs,
    )
    invalid = {
        pair: metrics for pair, metrics in report.items()
        if metrics.is_intersecting
    }
    if invalid:
        details = "; ".join(
            f"{pair[0]} / {pair[1]}: {metrics.intersection_count} intersecting panel pairs"
            for pair, metrics in invalid.items()
        )
        raise ValueError(
            f"Morphed aircraft contains cross-patch intersections: {details}."
        )
    return report
