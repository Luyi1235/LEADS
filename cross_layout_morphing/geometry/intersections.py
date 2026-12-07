"""Host-side triangle intersection checks for sectioned multi-patch aircraft.

The detector uses AABB sweep-and-prune for broad phase, segment/triangle tests
for transverse intersections, and 2-D polygon clipping for coplanar overlap.
It excludes contacts confined to topologically shared vertices or seam edges.
It is a geometric screening tool, not a watertight-mesh certification.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .aircraft import AircraftGeometry, assert_compatible_aircraft_geometries, morph_aircraft_points
from .quality import PatchSeam
from .sections import SectionedSurface, validate_morph_parameter


@dataclass(frozen=True)
class TriangleIntersection:
    """One intersecting triangle pair with source patch and cell identifiers."""

    patch_a: str
    cell_a: tuple[int, int]
    triangle_a: int
    patch_b: str
    cell_b: tuple[int, int]
    triangle_b: int
    kind: str
    points: tuple[tuple[float, float, float], ...]
    overlap_area: float = 0.0


@dataclass(frozen=True)
class AircraftIntersectionReport:
    """Summary and detailed records from a multi-patch triangle intersection scan."""

    scale: float
    tolerance: float
    candidate_pair_count: int
    tested_pair_count: int
    degenerate_triangle_count: int
    intersections: tuple[TriangleIntersection, ...]

    @property
    def intersection_count(self) -> int:
        return len(self.intersections)

    @property
    def self_intersection_count(self) -> int:
        return sum(item.patch_a == item.patch_b for item in self.intersections)

    @property
    def cross_patch_intersection_count(self) -> int:
        return sum(item.patch_a != item.patch_b for item in self.intersections)

    @property
    def has_intersections(self) -> bool:
        return bool(self.intersections)


@dataclass(frozen=True)
class _Triangle:
    patch_id: str
    cell_i: int
    cell_j: int
    local_index: int
    points: np.ndarray
    vertex_ids: tuple[int, int, int]
    bounds_min: np.ndarray
    bounds_max: np.ndarray


class _DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a: int, b: int) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return
        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a
        self.parent[root_b] = root_a
        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1


def _edge_nodes(surface: SectionedSurface, edge: str) -> tuple[np.ndarray, np.ndarray]:
    n_span, n_curve = surface.points.shape[:2]
    if edge == "span_start":
        indices = np.arange(n_curve, dtype=int)
        parameters = surface.curve_eta
    elif edge == "span_end":
        indices = (n_span - 1) * n_curve + np.arange(n_curve, dtype=int)
        parameters = surface.curve_eta
    elif edge == "curve_start":
        indices = np.arange(n_span, dtype=int) * n_curve
        parameters = surface.span_eta
    elif edge == "curve_end":
        indices = np.arange(n_span, dtype=int) * n_curve + (n_curve - 1)
        parameters = surface.span_eta
    else:
        raise ValueError("Invalid patch seam edge.")
    return indices, parameters


def _build_vertex_equivalence(
    aircraft: AircraftGeometry,
    seams: Mapping[str, PatchSeam] | None,
    offsets: Mapping[str, int],
    total_vertices: int,
    tolerance: float,
) -> _DisjointSet:
    sets = _DisjointSet(total_vertices)
    if seams is None:
        return sets
    if not isinstance(seams, Mapping):
        raise TypeError("seams must be a mapping of seam IDs to PatchSeam objects.")

    for seam_id in sorted(seams):
        seam = seams[seam_id]
        if not isinstance(seam, PatchSeam):
            raise TypeError(f"Seam {seam_id!r} must be a PatchSeam.")
        if seam_id != seam.seam_id:
            raise ValueError(f"Seam mapping key {seam_id!r} does not match its seam ID.")
        if seam.patch_a not in aircraft.patches or seam.patch_b not in aircraft.patches:
            raise KeyError(f"Seam {seam_id!r} references a missing patch.")

        surface_a = aircraft.patches[seam.patch_a].surface
        surface_b = aircraft.patches[seam.patch_b].surface
        nodes_a, parameter_a = _edge_nodes(surface_a, seam.edge_a)
        nodes_b, parameter_b = _edge_nodes(surface_b, seam.edge_b)
        if seam.reverse_b:
            nodes_b = nodes_b[::-1]
            parameter_b = 1.0 - parameter_b[::-1]
        if parameter_a.shape != parameter_b.shape or not np.allclose(
            parameter_a, parameter_b, rtol=0.0, atol=1.0e-10
        ):
            raise ValueError(
                f"Seam {seam_id!r} must have matching edge parameter grids "
                "to define shared topological nodes."
            )

        points_a = surface_a.points.reshape(-1, 3)[nodes_a]
        points_b = surface_b.points.reshape(-1, 3)[nodes_b]
        coincident = np.linalg.norm(points_a - points_b, axis=1) <= tolerance
        for node_a, node_b, is_coincident in zip(nodes_a, nodes_b, coincident):
            if is_coincident:
                sets.union(
                    offsets[seam.patch_a] + int(node_a),
                    offsets[seam.patch_b] + int(node_b),
                )
    return sets


def _triangulate_aircraft(
    aircraft: AircraftGeometry,
    seams: Mapping[str, PatchSeam] | None,
    tolerance: float,
) -> tuple[list[_Triangle], int]:
    offsets: dict[str, int] = {}
    total_vertices = 0
    for patch_id in aircraft.patch_ids:
        offsets[patch_id] = total_vertices
        n_span, n_curve = aircraft.patches[patch_id].surface.points.shape[:2]
        total_vertices += n_span * n_curve

    equivalence = _build_vertex_equivalence(
        aircraft, seams, offsets, total_vertices, tolerance
    )
    triangles: list[_Triangle] = []
    degenerate_count = 0
    for patch_id in aircraft.patch_ids:
        surface = aircraft.patches[patch_id].surface
        points = surface.points
        n_curve = points.shape[1]
        flat_ids = np.arange(points.shape[0] * n_curve, dtype=int).reshape(
            points.shape[:2]
        )
        for i in range(points.shape[0] - 1):
            for j in range(points.shape[1] - 1):
                cell_points = (
                    points[i, j],
                    points[i + 1, j],
                    points[i + 1, j + 1],
                    points[i, j + 1],
                )
                cell_ids = (
                    int(flat_ids[i, j]),
                    int(flat_ids[i + 1, j]),
                    int(flat_ids[i + 1, j + 1]),
                    int(flat_ids[i, j + 1]),
                )
                for local_index, corner_indices in enumerate(((0, 1, 2), (0, 2, 3))):
                    tri_points = np.asarray(
                        [cell_points[index] for index in corner_indices],
                        dtype=float,
                    )
                    tri_ids = tuple(
                        equivalence.find(
                            offsets[patch_id] + cell_ids[index]
                        )
                        for index in corner_indices
                    )
                    cross = np.cross(
                        tri_points[1] - tri_points[0],
                        tri_points[2] - tri_points[0],
                    )
                    if float(np.linalg.norm(cross)) <= tolerance * max(
                        float(np.linalg.norm(np.ptp(points.reshape(-1, 3), axis=0))),
                        tolerance,
                    ):
                        degenerate_count += 1
                        continue
                    triangles.append(
                        _Triangle(
                            patch_id=patch_id,
                            cell_i=i,
                            cell_j=j,
                            local_index=local_index,
                            points=tri_points,
                            vertex_ids=tri_ids,
                            bounds_min=np.min(tri_points, axis=0),
                            bounds_max=np.max(tri_points, axis=0),
                        )
                    )
    return triangles, degenerate_count


def _candidate_pairs(
    triangles_a: list[_Triangle],
    triangles_b: list[_Triangle],
    tolerance: float,
    *,
    same_mesh: bool,
) -> list[tuple[int, int]]:
    """Return overlapping AABB pairs using a sweep on the x axis."""
    if not triangles_a or not triangles_b:
        return []
    min_b = np.asarray([item.bounds_min[0] for item in triangles_b])
    max_b = np.asarray([item.bounds_max[0] for item in triangles_b])
    order_b = np.argsort(min_b)
    sorted_min_b = min_b[order_b]
    order_a = np.argsort([item.bounds_min[0] for item in triangles_a])
    pairs: list[tuple[int, int]] = []

    for index_a in order_a:
        triangle_a = triangles_a[int(index_a)]
        stop = int(
            np.searchsorted(
                sorted_min_b,
                triangle_a.bounds_max[0] + tolerance,
                side="right",
            )
        )
        candidates = order_b[:stop]
        if candidates.size == 0:
            continue
        candidates = candidates[
            max_b[candidates] >= triangle_a.bounds_min[0] - tolerance
        ]
        for index_b in candidates:
            j = int(index_b)
            if same_mesh and j <= int(index_a):
                continue
            triangle_b = triangles_b[j]
            if np.any(
                triangle_a.bounds_max[1:] < triangle_b.bounds_min[1:] - tolerance
            ) or np.any(
                triangle_b.bounds_max[1:] < triangle_a.bounds_min[1:] - tolerance
            ):
                continue
            pairs.append((int(index_a), j))
    return pairs


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _clip_polygon_by_triangle(
    polygon: list[np.ndarray],
    clip_triangle: np.ndarray,
    epsilon: float,
) -> list[np.ndarray]:
    orientation = 1.0 if _cross2(
        clip_triangle[1] - clip_triangle[0],
        clip_triangle[2] - clip_triangle[0],
    ) >= 0.0 else -1.0
    output = polygon
    for edge_index in range(3):
        if not output:
            break
        clip_a = clip_triangle[edge_index]
        clip_b = clip_triangle[(edge_index + 1) % 3]
        edge = clip_b - clip_a
        source = output
        output = []
        previous = source[-1]
        previous_value = orientation * _cross2(edge, previous - clip_a)
        previous_inside = previous_value >= -epsilon
        for current in source:
            current_value = orientation * _cross2(edge, current - clip_a)
            current_inside = current_value >= -epsilon
            if current_inside != previous_inside:
                direction = current - previous
                denominator = _cross2(edge, direction)
                if abs(denominator) > np.finfo(float).tiny:
                    fraction = _cross2(edge, clip_a - previous) / denominator
                    output.append(previous + fraction * direction)
            if current_inside:
                output.append(current)
            previous = current
            previous_inside = current_inside
    return output


def _polygon_area_2d(points: list[np.ndarray]) -> float:
    if len(points) < 3:
        return 0.0
    values = np.asarray(points)
    return 0.5 * abs(
        float(
            np.dot(values[:, 0], np.roll(values[:, 1], -1))
            - np.dot(values[:, 1], np.roll(values[:, 0], -1))
        )
    )


def _unique_points(points: list[np.ndarray], tolerance: float) -> list[np.ndarray]:
    unique: list[np.ndarray] = []
    for point in points:
        if not any(np.linalg.norm(point - existing) <= tolerance for existing in unique):
            unique.append(np.asarray(point, dtype=float))
    return unique


def _point_in_triangle_3d(
    point: np.ndarray,
    triangle: np.ndarray,
    tolerance: float,
) -> bool:
    a, b, c = triangle
    v0, v1, v2 = b - a, c - a, point - a
    d00, d01, d11 = np.dot(v0, v0), np.dot(v0, v1), np.dot(v1, v1)
    d20, d21 = np.dot(v2, v0), np.dot(v2, v1)
    denominator = d00 * d11 - d01 * d01
    if abs(float(denominator)) <= np.finfo(float).tiny:
        return False
    v = (d11 * d20 - d01 * d21) / denominator
    w = (d00 * d21 - d01 * d20) / denominator
    u = 1.0 - v - w
    edge_scale = max(
        np.linalg.norm(v0), np.linalg.norm(v1), np.linalg.norm(c - b),
        np.finfo(float).tiny,
    )
    barycentric_tolerance = tolerance / edge_scale
    return (
        u >= -barycentric_tolerance
        and v >= -barycentric_tolerance
        and w >= -barycentric_tolerance
    )


def _segment_plane_hits(
    start: np.ndarray,
    end: np.ndarray,
    triangle: np.ndarray,
    normal: np.ndarray,
    tolerance: float,
) -> list[np.ndarray]:
    origin = triangle[0]
    d0 = float(np.dot(start - origin, normal))
    d1 = float(np.dot(end - origin, normal))
    normal_length = float(np.linalg.norm(normal))
    distance_tolerance = tolerance * normal_length
    hits: list[np.ndarray] = []

    if abs(d0) <= distance_tolerance and _point_in_triangle_3d(
        start, triangle, tolerance
    ):
        hits.append(start)
    if abs(d1) <= distance_tolerance and _point_in_triangle_3d(
        end, triangle, tolerance
    ):
        hits.append(end)
    if (d0 < -distance_tolerance and d1 > distance_tolerance) or (
        d0 > distance_tolerance and d1 < -distance_tolerance
    ):
        fraction = d0 / (d0 - d1)
        point = start + fraction * (end - start)
        if _point_in_triangle_3d(point, triangle, tolerance):
            hits.append(point)
    return hits


def _distance_to_segment(
    point: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
) -> float:
    direction = end - start
    denominator = float(np.dot(direction, direction))
    if denominator <= np.finfo(float).tiny:
        return float(np.linalg.norm(point - start))
    fraction = float(np.dot(point - start, direction) / denominator)
    fraction = min(1.0, max(0.0, fraction))
    return float(np.linalg.norm(point - (start + fraction * direction)))


def _confined_to_shared_topology(
    points: list[np.ndarray],
    triangle_a: _Triangle,
    triangle_b: _Triangle,
    tolerance: float,
) -> bool:
    shared = set(triangle_a.vertex_ids).intersection(triangle_b.vertex_ids)
    if not shared:
        return False
    shared_positions: list[np.ndarray] = []
    for vertex_id in shared:
        for triangle, vertex_ids in (
            (triangle_a.points, triangle_a.vertex_ids),
            (triangle_b.points, triangle_b.vertex_ids),
        ):
            if vertex_id in vertex_ids:
                shared_positions.append(
                    triangle[vertex_ids.index(vertex_id)]
                )
                break
    shared_positions = _unique_points(shared_positions, tolerance)
    if len(shared_positions) == 1:
        return all(
            np.linalg.norm(point - shared_positions[0]) <= tolerance
            for point in points
        )
    if len(shared_positions) >= 2:
        return all(
            _distance_to_segment(
                point, shared_positions[0], shared_positions[1]
            ) <= tolerance
            for point in points
        )
    return False


def _triangle_intersection(
    triangle_a: _Triangle,
    triangle_b: _Triangle,
    tolerance: float,
    *,
    include_touching: bool,
) -> tuple[str, list[np.ndarray], float] | None:
    a, b = triangle_a.points, triangle_b.points
    normal_a = np.cross(a[1] - a[0], a[2] - a[0])
    normal_b = np.cross(b[1] - b[0], b[2] - b[0])
    norm_a, norm_b = float(np.linalg.norm(normal_a)), float(np.linalg.norm(normal_b))
    parallel_measure = float(np.linalg.norm(np.cross(normal_a, normal_b)))
    parallel_tolerance = 1.0e-10 * norm_a * norm_b
    coplanar = (
        parallel_measure <= parallel_tolerance
        and np.max(np.abs((b - a[0]) @ normal_a)) <= tolerance * norm_a
    )

    if coplanar:
        drop_axis = int(np.argmax(np.abs(normal_a)))
        keep_axes = [axis for axis in range(3) if axis != drop_axis]
        a2 = a[:, keep_axes]
        b2 = b[:, keep_axes]
        edge_scale = max(
            max(float(np.linalg.norm(a[(index + 1) % 3] - a[index])) for index in range(3)),
            max(float(np.linalg.norm(b[(index + 1) % 3] - b[index])) for index in range(3)),
            np.finfo(float).tiny,
        )
        clipped = _clip_polygon_by_triangle(
            [point.copy() for point in a2],
            b2,
            tolerance * edge_scale,
        )
        area = _polygon_area_2d(clipped)
        area_tolerance = tolerance * edge_scale
        if area > area_tolerance:
            points_3d = []
            for point_2d in clipped:
                point_3d = np.zeros(3, dtype=float)
                point_3d[keep_axes] = point_2d
                plane_offset = float(np.dot(normal_a, a[0]))
                point_3d[drop_axis] = (
                    plane_offset
                    - np.dot(normal_a[keep_axes], point_2d)
                ) / normal_a[drop_axis]
                points_3d.append(point_3d)
            return "coplanar_overlap", _unique_points(points_3d, tolerance), area
        contacts = []
        for point_2d in clipped:
            point_3d = np.zeros(3, dtype=float)
            point_3d[keep_axes] = point_2d
            plane_offset = float(np.dot(normal_a, a[0]))
            point_3d[drop_axis] = (
                plane_offset - np.dot(normal_a[keep_axes], point_2d)
            ) / normal_a[drop_axis]
            contacts.append(point_3d)
        contacts = _unique_points(contacts, tolerance)
        if not contacts or not include_touching:
            return None
        if _confined_to_shared_topology(contacts, triangle_a, triangle_b, tolerance):
            return None
        return "coplanar_touch", contacts, 0.0

    hits: list[np.ndarray] = []
    for index in range(3):
        hits.extend(
            _segment_plane_hits(
                a[index], a[(index + 1) % 3], b, normal_b, tolerance
            )
        )
        hits.extend(
            _segment_plane_hits(
                b[index], b[(index + 1) % 3], a, normal_a, tolerance
            )
        )
    hits = _unique_points(hits, tolerance)
    if not hits:
        return None
    if _confined_to_shared_topology(hits, triangle_a, triangle_b, tolerance):
        return None
    if len(hits) >= 2:
        maximum_distance = max(
            float(np.linalg.norm(first - second))
            for index, first in enumerate(hits)
            for second in hits[index + 1 :]
        )
        if maximum_distance > tolerance:
            return "transverse_crossing", hits, 0.0
    if include_touching:
        return "point_touch", hits, 0.0
    return None


def aircraft_intersection_report(
    aircraft: AircraftGeometry,
    *,
    seams: Mapping[str, PatchSeam] | None = None,
    relative_tolerance: float = 1.0e-9,
    include_touching: bool = False,
) -> AircraftIntersectionReport:
    """Detect non-adjacent self- and cross-patch triangle intersections.

    Each structured quadrilateral panel is split along the same diagonal used
    by the surface-quality checks. AABB sweep-and-prune reduces candidate
    pairs before the narrow-phase tests. Contacts confined to a shared mesh
    vertex/edge, including coincident nodes paired by declared PatchSeams, are
    treated as expected adjacency and excluded.

    By default, isolated point touches and zero-area edge contacts are not
    counted as intersections. Coplanar overlap with positive area and
    transverse intersection segments are counted. Set include_touching=True
    to include non-topological point/edge contacts as well.

    This is a NumPy host-side diagnostic. It is not differentiable and does
    not prove watertightness, robust solid containment, or OML validity.
    """
    if not isinstance(aircraft, AircraftGeometry):
        raise TypeError("aircraft must be an AircraftGeometry.")
    tolerance_ratio = float(relative_tolerance)
    if not np.isfinite(tolerance_ratio) or tolerance_ratio < 0.0:
        raise ValueError("relative_tolerance must be finite and non-negative.")
    if not isinstance(include_touching, bool):
        raise TypeError("include_touching must be a boolean.")

    all_points = np.concatenate(
        [
            aircraft.patches[patch_id].surface.points.reshape(-1, 3)
            for patch_id in aircraft.patch_ids
        ],
        axis=0,
    )
    scale = float(np.linalg.norm(np.ptp(all_points, axis=0)))
    scale = max(scale, np.finfo(float).tiny)
    tolerance = tolerance_ratio * scale
    triangles, degenerate_count = _triangulate_aircraft(
        aircraft, seams, tolerance
    )
    by_patch = {
        patch_id: [
            item for item in triangles if item.patch_id == patch_id
        ]
        for patch_id in aircraft.patch_ids
    }

    intersections: list[TriangleIntersection] = []
    candidate_count = 0
    tested_count = 0
    patch_ids = aircraft.patch_ids
    for index_a, patch_a in enumerate(patch_ids):
        for patch_b in patch_ids[index_a:]:
            same_mesh = patch_a == patch_b
            triangles_a = by_patch[patch_a]
            triangles_b = by_patch[patch_b]
            candidates = _candidate_pairs(
                triangles_a,
                triangles_b,
                tolerance,
                same_mesh=same_mesh,
            )
            candidate_count += len(candidates)
            for triangle_index_a, triangle_index_b in candidates:
                tested_count += 1
                first = triangles_a[triangle_index_a]
                second = triangles_b[triangle_index_b]
                result = _triangle_intersection(
                    first,
                    second,
                    tolerance,
                    include_touching=include_touching,
                )
                if result is None:
                    continue
                kind, points, overlap_area = result
                intersections.append(
                    TriangleIntersection(
                        patch_a=first.patch_id,
                        cell_a=(first.cell_i, first.cell_j),
                        triangle_a=first.local_index,
                        patch_b=second.patch_id,
                        cell_b=(second.cell_i, second.cell_j),
                        triangle_b=second.local_index,
                        kind=kind,
                        points=tuple(
                            tuple(float(value) for value in point)
                            for point in points
                        ),
                        overlap_area=float(overlap_area),
                    )
                )

    return AircraftIntersectionReport(
        scale=scale,
        tolerance=tolerance,
        candidate_pair_count=candidate_count,
        tested_pair_count=tested_count,
        degenerate_triangle_count=degenerate_count,
        intersections=tuple(intersections),
    )


def morphed_aircraft_intersection_report(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    alpha: Any,
    *,
    seams: Mapping[str, PatchSeam] | None = None,
    relative_tolerance: float = 1.0e-9,
    include_touching: bool = False,
) -> AircraftIntersectionReport:
    """Run the intersection detector on an intermediate fixed-topology morph."""
    assert_compatible_aircraft_geometries(aircraft_a, aircraft_b)
    value = validate_morph_parameter(alpha)
    points = morph_aircraft_points(aircraft_a, aircraft_b, value)
    patches: dict[str, Any] = {}
    for patch_id in aircraft_a.patch_ids:
        source = aircraft_a.patches[patch_id]
        patches[patch_id] = type(source)(
            patch_id=source.patch_id,
            role=source.role,
            surface=SectionedSurface(
                span_eta=source.surface.span_eta,
                curve_eta=source.surface.curve_eta,
                points=np.asarray(points[patch_id], dtype=float),
                name=f"{patch_id}_morphed",
            ),
            parent_id=source.parent_id,
        )
    morphed = AircraftGeometry(patches, name=f"{aircraft_a.name}_morphed_{value:g}")
    return aircraft_intersection_report(
        morphed,
        seams=seams,
        relative_tolerance=relative_tolerance,
        include_touching=include_touching,
    )
