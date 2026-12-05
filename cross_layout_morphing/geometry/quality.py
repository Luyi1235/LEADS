"""Host-side geometric quality checks for sectioned aircraft surfaces.

These checks identify collapsed edges and degenerate quadrilateral panels.
They are preprocessing/validation utilities, not differentiable constraints
and not a substitute for a full self-intersection or watertightness test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .aircraft import AircraftGeometry
from .sections import SectionedSurface


@dataclass(frozen=True)
class SurfaceQualityMetrics:
    """Basic geometric quality metrics for one SectionedSurface."""

    is_valid: bool
    scale: float
    minimum_edge_length: float
    minimum_panel_area: float
    degenerate_edge_count: int
    degenerate_panel_count: int
    minimum_adjacent_normal_dot: float | None


def surface_quality_metrics(
    surface: SectionedSurface,
    *,
    relative_tolerance: float = 1.0e-10,
) -> SurfaceQualityMetrics:
    """Compute edge-collapse and panel-degeneracy metrics.

    Tolerances are scaled by the surface bounding-box diagonal so that the
    same check behaves consistently for aircraft represented in different
    length units. A panel is split into two triangles for its area estimate.
    """
    if not isinstance(surface, SectionedSurface):
        raise TypeError("surface must be a SectionedSurface.")
    tolerance = float(relative_tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("relative_tolerance must be finite and non-negative.")

    points = surface.points
    extents = np.ptp(points.reshape(-1, 3), axis=0)
    scale = float(np.linalg.norm(extents))
    length_tolerance = tolerance * scale
    area_tolerance = tolerance * scale * scale

    span_edges = np.diff(points, axis=0)
    curve_edges = np.diff(points, axis=1)
    edge_lengths = np.concatenate(
        (
            np.linalg.norm(span_edges, axis=-1).ravel(),
            np.linalg.norm(curve_edges, axis=-1).ravel(),
        )
    )

    p00 = points[:-1, :-1, :]
    p10 = points[1:, :-1, :]
    p11 = points[1:, 1:, :]
    p01 = points[:-1, 1:, :]
    triangle_1 = np.cross(p10 - p00, p11 - p00)
    triangle_2 = np.cross(p11 - p00, p01 - p00)
    triangle_1_norm = np.linalg.norm(triangle_1, axis=-1)
    triangle_2_norm = np.linalg.norm(triangle_2, axis=-1)
    panel_areas = 0.5 * (triangle_1_norm + triangle_2_norm)

    degenerate_edges = int(np.count_nonzero(edge_lengths <= length_tolerance))
    degenerate_panels = int(np.count_nonzero(panel_areas <= area_tolerance))

    panel_normals = triangle_1 + triangle_2
    normal_lengths = np.linalg.norm(panel_normals, axis=-1, keepdims=True)
    unit_normals = np.divide(
        panel_normals,
        normal_lengths,
        out=np.zeros_like(panel_normals),
        where=normal_lengths > 0.0,
    )
    adjacent_dots: list[np.ndarray] = []
    if unit_normals.shape[0] > 1:
        adjacent_dots.append(
            np.sum(unit_normals[1:, :, :] * unit_normals[:-1, :, :], axis=-1)
        )
    if unit_normals.shape[1] > 1:
        adjacent_dots.append(
            np.sum(unit_normals[:, 1:, :] * unit_normals[:, :-1, :], axis=-1)
        )
    if adjacent_dots:
        minimum_normal_dot = float(
            min(np.min(values) for values in adjacent_dots)
        )
    else:
        minimum_normal_dot = None

    return SurfaceQualityMetrics(
        is_valid=(degenerate_edges == 0 and degenerate_panels == 0),
        scale=scale,
        minimum_edge_length=float(np.min(edge_lengths)),
        minimum_panel_area=float(np.min(panel_areas)),
        degenerate_edge_count=degenerate_edges,
        degenerate_panel_count=degenerate_panels,
        minimum_adjacent_normal_dot=minimum_normal_dot,
    )


def assert_surface_quality(
    surface: SectionedSurface,
    *,
    relative_tolerance: float = 1.0e-10,
) -> SurfaceQualityMetrics:
    """Raise ValueError if a surface contains collapsed edges or panels."""
    metrics = surface_quality_metrics(
        surface,
        relative_tolerance=relative_tolerance,
    )
    if not metrics.is_valid:
        raise ValueError(
            "Surface contains degenerate geometry: "
            f"{metrics.degenerate_edge_count} collapsed edges and "
            f"{metrics.degenerate_panel_count} degenerate panels."
        )
    return metrics


def aircraft_quality_metrics(
    aircraft: AircraftGeometry,
    *,
    relative_tolerance: float = 1.0e-10,
) -> dict[str, SurfaceQualityMetrics]:
    """Return per-patch quality metrics for an AircraftGeometry."""
    if not isinstance(aircraft, AircraftGeometry):
        raise TypeError("aircraft must be an AircraftGeometry.")
    return {
        patch_id: surface_quality_metrics(
            aircraft.patches[patch_id].surface,
            relative_tolerance=relative_tolerance,
        )
        for patch_id in aircraft.patch_ids
    }


def assert_aircraft_quality(
    aircraft: AircraftGeometry,
    *,
    relative_tolerance: float = 1.0e-10,
) -> dict[str, SurfaceQualityMetrics]:
    """Raise once with all patch IDs that contain degenerate geometry."""
    report = aircraft_quality_metrics(
        aircraft,
        relative_tolerance=relative_tolerance,
    )
    invalid = {
        patch_id: metrics
        for patch_id, metrics in report.items()
        if not metrics.is_valid
    }
    if invalid:
        details = "; ".join(
            f"{patch_id}: {metrics.degenerate_edge_count} collapsed edges, "
            f"{metrics.degenerate_panel_count} degenerate panels"
            for patch_id, metrics in invalid.items()
        )
        raise ValueError(f"Aircraft geometry contains invalid patches: {details}.")
    return report
