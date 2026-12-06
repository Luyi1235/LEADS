"""Host-side geometric quality checks for sectioned aircraft surfaces.

These checks identify collapsed edges and degenerate quadrilateral panels.
They are preprocessing/validation utilities, not differentiable constraints
and not a substitute for a full self-intersection or watertightness test.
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
from .sections import SectionedSurface, validate_morph_parameter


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



_SEAM_EDGES = {"span_start", "span_end", "curve_start", "curve_end"}


@dataclass(frozen=True)
class PatchSeam:
    """Declare two parameter-space edges that should meet as one seam."""

    seam_id: str
    patch_a: str
    edge_a: str
    patch_b: str
    edge_b: str
    reverse_b: bool = False
    c1_required: bool = True
    transverse_scale_a: float = 1.0
    transverse_scale_b: float = 1.0

    def __post_init__(self) -> None:
        for field_name in ("seam_id", "patch_a", "patch_b"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")
            if value != value.strip():
                raise ValueError(f"{field_name} must not contain surrounding whitespace.")
        if self.patch_a == self.patch_b:
            raise ValueError("A patch seam must connect two distinct patches.")
        if self.edge_a not in _SEAM_EDGES or self.edge_b not in _SEAM_EDGES:
            raise ValueError(
                "Seam edges must be span_start, span_end, curve_start or curve_end."
            )
        if not isinstance(self.reverse_b, bool):
            raise TypeError("reverse_b must be a boolean.")
        if not isinstance(self.c1_required, bool):
            raise TypeError("c1_required must be a boolean.")
        for field_name in ("transverse_scale_a", "transverse_scale_b"):
            value = float(getattr(self, field_name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{field_name} must be finite and strictly positive.")
            object.__setattr__(self, field_name, value)


@dataclass(frozen=True)
class SeamQualityMetrics:
    """Gap statistics for two corresponding patch boundary curves."""

    is_closed: bool
    sample_count: int
    maximum_gap: float
    rms_gap: float
    mean_gap: float
    tolerance: float


def _surface_edge(surface: SectionedSurface, edge: str) -> tuple[np.ndarray, np.ndarray]:
    if edge == "span_start":
        return surface.curve_eta, surface.points[0, :, :]
    if edge == "span_end":
        return surface.curve_eta, surface.points[-1, :, :]
    if edge == "curve_start":
        return surface.span_eta, surface.points[:, 0, :]
    if edge == "curve_end":
        return surface.span_eta, surface.points[:, -1, :]
    raise ValueError(
        "edge must be span_start, span_end, curve_start or curve_end."
    )


def _resample_edge(
    parameter: np.ndarray,
    points: np.ndarray,
    target_parameter: np.ndarray,
    *,
    reverse: bool = False,
) -> np.ndarray:
    if reverse:
        parameter = 1.0 - parameter[::-1]
        points = points[::-1, :]
    output = np.empty((target_parameter.size, 3), dtype=float)
    for axis in range(3):
        output[:, axis] = np.interp(
            target_parameter,
            parameter,
            points[:, axis],
        )
    return output


def _seam_metrics_from_points(
    points_a: np.ndarray,
    points_b: np.ndarray,
    *,
    relative_tolerance: float,
) -> SeamQualityMetrics:
    if points_a.shape != points_b.shape or points_a.ndim != 2 or points_a.shape[1] != 3:
        raise ValueError("Resampled seam edges must have identical (n, 3) shapes.")
    gaps = np.linalg.norm(points_a - points_b, axis=1)
    scale = float(np.linalg.norm(np.ptp(
        np.concatenate((points_a, points_b), axis=0), axis=0
    )))
    tolerance = float(relative_tolerance) * scale
    maximum_gap = float(np.max(gaps))
    return SeamQualityMetrics(
        is_closed=bool(maximum_gap <= tolerance),
        sample_count=int(gaps.size),
        maximum_gap=maximum_gap,
        rms_gap=float(np.sqrt(np.mean(gaps * gaps))),
        mean_gap=float(np.mean(gaps)),
        tolerance=tolerance,
    )


def _validate_seam_tolerance(relative_tolerance: float) -> float:
    tolerance = float(relative_tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("relative_tolerance must be finite and non-negative.")
    return tolerance


def compare_patch_seam(
    aircraft: AircraftGeometry,
    seam: PatchSeam,
    *,
    relative_tolerance: float = 1.0e-8,
) -> SeamQualityMetrics:
    """Measure the gap between two named boundary edges in one aircraft."""
    if not isinstance(aircraft, AircraftGeometry):
        raise TypeError("aircraft must be an AircraftGeometry.")
    if not isinstance(seam, PatchSeam):
        raise TypeError("seam must be a PatchSeam.")
    tolerance = _validate_seam_tolerance(relative_tolerance)
    if seam.patch_a not in aircraft.patches:
        raise KeyError(f"Seam {seam.seam_id!r} references missing patch {seam.patch_a!r}.")
    if seam.patch_b not in aircraft.patches:
        raise KeyError(f"Seam {seam.seam_id!r} references missing patch {seam.patch_b!r}.")

    parameter_a, edge_a = _surface_edge(
        aircraft.patches[seam.patch_a].surface, seam.edge_a
    )
    parameter_b, edge_b = _surface_edge(
        aircraft.patches[seam.patch_b].surface, seam.edge_b
    )
    n_samples = max(parameter_a.size, parameter_b.size)
    common_parameter = np.linspace(0.0, 1.0, n_samples)
    edge_a_resampled = _resample_edge(parameter_a, edge_a, common_parameter)
    edge_b_resampled = _resample_edge(
        parameter_b,
        edge_b,
        common_parameter,
        reverse=seam.reverse_b,
    )
    return _seam_metrics_from_points(
        edge_a_resampled,
        edge_b_resampled,
        relative_tolerance=tolerance,
    )


def aircraft_seam_metrics(
    aircraft: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    *,
    relative_tolerance: float = 1.0e-8,
) -> dict[str, SeamQualityMetrics]:
    """Return seam-gap metrics keyed by the declared seam IDs."""
    if not isinstance(seams, Mapping) or not seams:
        raise ValueError("seams must be a non-empty mapping.")
    report: dict[str, SeamQualityMetrics] = {}
    for seam_id in sorted(seams):
        seam = seams[seam_id]
        if not isinstance(seam, PatchSeam):
            raise TypeError(f"Seam {seam_id!r} must be a PatchSeam.")
        if seam_id != seam.seam_id:
            raise ValueError(
                f"Seam mapping key {seam_id!r} does not match seam ID {seam.seam_id!r}."
            )
        report[seam_id] = compare_patch_seam(
            aircraft,
            seam,
            relative_tolerance=relative_tolerance,
        )
    return report


def assert_aircraft_seams_closed(
    aircraft: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    *,
    relative_tolerance: float = 1.0e-8,
) -> dict[str, SeamQualityMetrics]:
    """Raise ValueError if any declared patch seam exceeds its scaled tolerance."""
    report = aircraft_seam_metrics(
        aircraft,
        seams,
        relative_tolerance=relative_tolerance,
    )
    open_seams = {
        seam_id: metrics for seam_id, metrics in report.items()
        if not metrics.is_closed
    }
    if open_seams:
        details = "; ".join(
            f"{seam_id}: max gap {metrics.maximum_gap:.6e} "
            f"(tolerance {metrics.tolerance:.6e})"
            for seam_id, metrics in open_seams.items()
        )
        raise ValueError(f"Aircraft geometry contains open patch seams: {details}.")
    return report


def morphed_aircraft_seam_metrics(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    alpha: Any,
    *,
    relative_tolerance: float = 1.0e-8,
) -> dict[str, SeamQualityMetrics]:
    """Measure patch seams at a host-side intermediate morph parameter.

    Each edge is resampled to a common normalized parameter before endpoint
    interpolation. This is a NumPy validation helper and must not be called
    from inside a JAX trace.
    """
    assert_compatible_aircraft_geometries(aircraft_a, aircraft_b)
    value = validate_morph_parameter(alpha)
    tolerance = _validate_seam_tolerance(relative_tolerance)
    if not isinstance(seams, Mapping) or not seams:
        raise ValueError("seams must be a non-empty mapping.")

    report: dict[str, SeamQualityMetrics] = {}
    for seam_id in sorted(seams):
        seam = seams[seam_id]
        if not isinstance(seam, PatchSeam):
            raise TypeError(f"Seam {seam_id!r} must be a PatchSeam.")
        if seam_id != seam.seam_id:
            raise ValueError(
                f"Seam mapping key {seam_id!r} does not match seam ID {seam.seam_id!r}."
            )
        for patch_id in (seam.patch_a, seam.patch_b):
            if patch_id not in aircraft_a.patches:
                raise KeyError(f"Seam {seam_id!r} references missing patch {patch_id!r}.")

        surface_a0 = aircraft_a.patches[seam.patch_a].surface
        surface_b0 = aircraft_a.patches[seam.patch_b].surface
        surface_a1 = aircraft_b.patches[seam.patch_a].surface
        surface_b1 = aircraft_b.patches[seam.patch_b].surface
        param_a0, edge_a0 = _surface_edge(surface_a0, seam.edge_a)
        param_b0, edge_b0 = _surface_edge(surface_b0, seam.edge_b)
        param_a1, edge_a1 = _surface_edge(surface_a1, seam.edge_a)
        param_b1, edge_b1 = _surface_edge(surface_b1, seam.edge_b)
        n_samples = max(
            param_a0.size, param_b0.size, param_a1.size, param_b1.size
        )
        common_parameter = np.linspace(0.0, 1.0, n_samples)

        edge_a_start = _resample_edge(param_a0, edge_a0, common_parameter)
        edge_a_end = _resample_edge(param_a1, edge_a1, common_parameter)
        edge_b_start = _resample_edge(
            param_b0, edge_b0, common_parameter, reverse=seam.reverse_b
        )
        edge_b_end = _resample_edge(
            param_b1, edge_b1, common_parameter, reverse=seam.reverse_b
        )
        morphed_a = (1.0 - value) * edge_a_start + value * edge_a_end
        morphed_b = (1.0 - value) * edge_b_start + value * edge_b_end
        report[seam_id] = _seam_metrics_from_points(
            morphed_a,
            morphed_b,
            relative_tolerance=tolerance,
        )
    return report


def morphed_aircraft_quality_metrics(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    alpha: Any,
    *,
    relative_tolerance: float = 1.0e-10,
) -> dict[str, SurfaceQualityMetrics]:
    """Evaluate per-patch edge/panel quality at a host-side morph parameter."""
    assert_compatible_aircraft_geometries(aircraft_a, aircraft_b)
    value = validate_morph_parameter(alpha)
    points = morph_aircraft_points(aircraft_a, aircraft_b, value)
    report: dict[str, SurfaceQualityMetrics] = {}
    for patch_id in aircraft_a.patch_ids:
        source = aircraft_a.patches[patch_id].surface
        morphed_surface = SectionedSurface(
            span_eta=source.span_eta,
            curve_eta=source.curve_eta,
            points=np.asarray(points[patch_id], dtype=float),
            name=f"{patch_id}_morphed",
        )
        report[patch_id] = surface_quality_metrics(
            morphed_surface,
            relative_tolerance=relative_tolerance,
        )
    return report
