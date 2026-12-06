"""Host-side non-adjacent panel self-intersection checks.

The routines operate on the triangulated representation of a SectionedSurface.
They are intended as geometry-validation gates before aerodynamic analysis,
not as differentiable constraints or a substitute for full OML validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .aircraft import (
    AircraftGeometry,
    assert_compatible_aircraft_geometries,
    morph_aircraft_points,
)
from .quality import assert_surface_quality
from .sections import SectionedSurface, validate_morph_parameter


@dataclass(frozen=True)
class SelfIntersectionMetrics:
    """Non-adjacent panel intersection summary for one surface.

    Panel indices are zero-based (span_panel_index, curve_panel_index).
    intersection_count counts intersecting panel pairs, not individual
    triangle pairs. intersecting_panel_pairs is capped by max_reported_pairs
    while the count always covers all detected pairs.
    """

    is_self_intersecting: bool
    panel_count: int
    candidate_panel_pair_count: int
    tested_triangle_pair_count: int
    intersection_count: int
    intersecting_panel_pairs: tuple[
        tuple[tuple[int, int], tuple[int, int]], ...
    ]
    truncated: bool
    tolerance: float


def _triangle_intersects_triangle(
    triangle_a: np.ndarray,
    triangle_b: np.ndarray,
    tolerance: float,
) -> bool:
    """Test two non-degenerate triangles with a 3-D separating-axis test.

    Face normals and edge cross-products cover non-coplanar triangles. The
    in-plane edge normals are also included so coplanar, disjoint triangles
    have a separating axis.
    """
    edges_a = np.roll(triangle_a, -1, axis=0) - triangle_a
    edges_b = np.roll(triangle_b, -1, axis=0) - triangle_b
    normal_a = np.cross(edges_a[0], edges_a[1])
    normal_b = np.cross(edges_b[0], edges_b[1])

    axes = [normal_a, normal_b]
    axes.extend(np.cross(edge_a, edge_b) for edge_a in edges_a for edge_b in edges_b)
    axes.extend(np.cross(normal_a, edge_a) for edge_a in edges_a)
    axes.extend(np.cross(normal_b, edge_b) for edge_b in edges_b)

    for axis in axes:
        axis_length = float(np.linalg.norm(axis))
        if axis_length <= np.finfo(float).tiny:
            continue
        unit_axis = axis / axis_length
        projection_a = triangle_a @ unit_axis
        projection_b = triangle_b @ unit_axis
        if (
            float(np.max(projection_a)) < float(np.min(projection_b)) - tolerance
            or float(np.max(projection_b)) < float(np.min(projection_a)) - tolerance
        ):
            return False
    return True


def surface_self_intersection_metrics(
    surface: SectionedSurface,
    *,
    relative_tolerance: float = 1.0e-10,
    max_reported_pairs: int = 100,
) -> SelfIntersectionMetrics:
    """Detect intersections between non-adjacent quadrilateral panels.

    Each quadrilateral is split along the (span_start, curve_start) to
    (span_end, curve_end) diagonal. A bounding-box broad phase avoids most
    triangle tests. Panel pairs sharing a grid node are excluded because
    their contact is part of the structured mesh topology.

    This is a host-side NumPy check with quadratic worst-case panel-pair
    scaling. It does not test intersections between distinct patches, and
    should be run on validation meshes rather than inside a JAX objective.
    """
    if not isinstance(surface, SectionedSurface):
        raise TypeError("surface must be a SectionedSurface.")

    tolerance_fraction = float(relative_tolerance)
    if not np.isfinite(tolerance_fraction) or tolerance_fraction < 0.0:
        raise ValueError("relative_tolerance must be finite and non-negative.")
    if (
        isinstance(max_reported_pairs, bool)
        or int(max_reported_pairs) != max_reported_pairs
        or max_reported_pairs < 0
    ):
        raise ValueError("max_reported_pairs must be a non-negative integer.")

    # The intersection test assumes non-degenerate panels. Keep that
    # precondition explicit rather than silently skipping collapsed triangles.
    assert_surface_quality(surface, relative_tolerance=tolerance_fraction)

    points = surface.points
    extents = np.ptp(points.reshape(-1, 3), axis=0)
    scale = float(np.linalg.norm(extents))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("Surface must have a positive finite bounding-box scale.")
    tolerance = tolerance_fraction * scale

    p00 = points[:-1, :-1, :]
    p10 = points[1:, :-1, :]
    p11 = points[1:, 1:, :]
    p01 = points[:-1, 1:, :]

    # Shape: (n_span_panels, n_curve_panels, 2 triangles, 3 vertices, 3 xyz).
    triangles = np.stack(
        (
            np.stack((p00, p10, p11), axis=-2),
            np.stack((p00, p11, p01), axis=-2),
        ),
        axis=-3,
    )
    n_span_panels, n_curve_panels = triangles.shape[:2]
    panel_count = n_span_panels * n_curve_panels
    triangles = triangles.reshape(panel_count, 2, 3, 3)

    quads = np.stack((p00, p10, p11, p01), axis=-2).reshape(
        panel_count, 4, 3
    )
    panel_min = np.min(quads, axis=1)
    panel_max = np.max(quads, axis=1)

    candidate_count = 0
    tested_triangle_count = 0
    intersection_count = 0
    reported_pairs: list[
        tuple[tuple[int, int], tuple[int, int]]
    ] = []

    for first in range(panel_count - 1):
        remaining = np.arange(first + 1, panel_count)
        overlaps = np.all(
            panel_max[first][None, :] + tolerance >= panel_min[remaining],
            axis=1,
        ) & np.all(
            panel_max[remaining] + tolerance >= panel_min[first][None, :],
            axis=1,
        )
        candidates = remaining[np.flatnonzero(overlaps)]

        first_span, first_curve = divmod(first, n_curve_panels)
        for second in candidates:
            second_span, second_curve = divmod(int(second), n_curve_panels)

            # Panels with indices differing by at most one in both parameter
            # directions share a vertex, edge, or face-neighbour relation.
            if (
                abs(first_span - second_span) <= 1
                and abs(first_curve - second_curve) <= 1
            ):
                continue

            candidate_count += 1
            intersects = False
            for triangle_a in triangles[first]:
                for triangle_b in triangles[int(second)]:
                    tested_triangle_count += 1
                    if _triangle_intersects_triangle(
                        triangle_a, triangle_b, tolerance
                    ):
                        intersects = True
                        break
                if intersects:
                    break

            if intersects:
                intersection_count += 1
                if len(reported_pairs) < int(max_reported_pairs):
                    reported_pairs.append(
                        (
                            (first_span, first_curve),
                            (second_span, second_curve),
                        )
                    )

    return SelfIntersectionMetrics(
        is_self_intersecting=intersection_count > 0,
        panel_count=panel_count,
        candidate_panel_pair_count=candidate_count,
        tested_triangle_pair_count=tested_triangle_count,
        intersection_count=intersection_count,
        intersecting_panel_pairs=tuple(reported_pairs),
        truncated=intersection_count > len(reported_pairs),
        tolerance=tolerance,
    )


def assert_no_surface_self_intersections(
    surface: SectionedSurface,
    *,
    relative_tolerance: float = 1.0e-10,
    max_reported_pairs: int = 100,
) -> SelfIntersectionMetrics:
    """Raise ValueError if non-adjacent panels intersect."""
    metrics = surface_self_intersection_metrics(
        surface,
        relative_tolerance=relative_tolerance,
        max_reported_pairs=max_reported_pairs,
    )
    if metrics.is_self_intersecting:
        details = ", ".join(
            f"{panel_a}<->{panel_b}"
            for panel_a, panel_b in metrics.intersecting_panel_pairs
        )
        suffix = " (additional pairs omitted)" if metrics.truncated else ""
        raise ValueError(
            f"Surface contains {metrics.intersection_count} non-adjacent "
            f"panel intersection(s): {details}{suffix}."
        )
    return metrics


def aircraft_self_intersection_metrics(
    aircraft: AircraftGeometry,
    *,
    relative_tolerance: float = 1.0e-10,
    max_reported_pairs: int = 100,
) -> dict[str, SelfIntersectionMetrics]:
    """Return non-adjacent self-intersection metrics for each aircraft patch.

    Intersections between two different patches are intentionally not tested;
    those require explicit seam/patch adjacency information.
    """
    if not isinstance(aircraft, AircraftGeometry):
        raise TypeError("aircraft must be an AircraftGeometry.")
    return {
        patch_id: surface_self_intersection_metrics(
            aircraft.patches[patch_id].surface,
            relative_tolerance=relative_tolerance,
            max_reported_pairs=max_reported_pairs,
        )
        for patch_id in aircraft.patch_ids
    }


def assert_no_aircraft_self_intersections(
    aircraft: AircraftGeometry,
    *,
    relative_tolerance: float = 1.0e-10,
    max_reported_pairs: int = 100,
) -> dict[str, SelfIntersectionMetrics]:
    """Raise once with all patches containing non-adjacent intersections."""
    report = aircraft_self_intersection_metrics(
        aircraft,
        relative_tolerance=relative_tolerance,
        max_reported_pairs=max_reported_pairs,
    )
    invalid = {
        patch_id: metrics
        for patch_id, metrics in report.items()
        if metrics.is_self_intersecting
    }
    if invalid:
        details = "; ".join(
            f"{patch_id}: {metrics.intersection_count} panel-pair intersection(s)"
            for patch_id, metrics in invalid.items()
        )
        raise ValueError(f"Aircraft contains self-intersecting patches: {details}.")
    return report


def morphed_aircraft_self_intersection_metrics(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    alpha: Any,
    *,
    relative_tolerance: float = 1.0e-10,
    max_reported_pairs: int = 100,
) -> dict[str, SelfIntersectionMetrics]:
    """Check each patch at one host-side intermediate morph fraction.

    The function materializes NumPy point arrays and is therefore a
    validation utility, not a differentiable JAX constraint.
    """
    assert_compatible_aircraft_geometries(aircraft_a, aircraft_b)
    value = validate_morph_parameter(alpha)
    point_arrays = morph_aircraft_points(aircraft_a, aircraft_b, value, xp=np)

    report: dict[str, SelfIntersectionMetrics] = {}
    for patch_id in aircraft_a.patch_ids:
        source = aircraft_a.patches[patch_id].surface
        morphed_surface = SectionedSurface(
            span_eta=source.span_eta,
            curve_eta=source.curve_eta,
            points=np.asarray(point_arrays[patch_id], dtype=float),
            name=f"{patch_id}_morphed",
        )
        report[patch_id] = surface_self_intersection_metrics(
            morphed_surface,
            relative_tolerance=relative_tolerance,
            max_reported_pairs=max_reported_pairs,
        )
    return report


def assert_no_morphed_aircraft_self_intersections(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    alpha: Any,
    *,
    relative_tolerance: float = 1.0e-10,
    max_reported_pairs: int = 100,
) -> dict[str, SelfIntersectionMetrics]:
    """Raise if any patch intersects at the requested morph fraction."""
    report = morphed_aircraft_self_intersection_metrics(
        aircraft_a,
        aircraft_b,
        alpha,
        relative_tolerance=relative_tolerance,
        max_reported_pairs=max_reported_pairs,
    )
    invalid = {
        patch_id: metrics
        for patch_id, metrics in report.items()
        if metrics.is_self_intersecting
    }
    if invalid:
        details = "; ".join(
            f"{patch_id}: {metrics.intersection_count} panel-pair intersection(s)"
            for patch_id, metrics in invalid.items()
        )
        raise ValueError(
            f"Morphed aircraft contains self-intersecting patches at "
            f"alpha={float(validate_morph_parameter(alpha)):g}: {details}."
        )
    return report
