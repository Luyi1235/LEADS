"""Distributed, endpoint-preserving seam fairing on fixed patch grids.

This is an experimental camber-surface correction, not an OML reconstruction.
A compact polynomial profile distributes derivative changes over several rows.
A morph envelope preserves both original endpoint point arrays exactly.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .aircraft import AircraftGeometry, morph_aircraft_points
from .constraints import _edge_node_indices, _edge_points, _validated_seams
from .continuity import (
    _differentiate_axis, _edge_end_sign, _edge_start_sign,
    _seam_derivative_pairs,
)
from .quality import PatchSeam


def _fairing_profile(grid, edge, width):
    """Normalize a compact C2 cutoff profile by its discrete edge derivative."""
    at_start = edge.endswith("_start")
    distance = grid - grid[0] if at_start else grid[-1] - grid
    normalized = distance / (grid[-1] - grid[0])
    profile = normalized * np.maximum(1.0 - normalized / width, 0.0) ** 3
    if np.count_nonzero(profile) < 2:
        raise ValueError("Fairing width must cover at least two interior samples.")
    derivative = _differentiate_axis(profile, grid, axis=0, xp=np)
    response = float(derivative[0 if at_start else -1])
    if not np.isfinite(response) or abs(response) <= 1e-12:
        raise ValueError("Fairing profile has a singular boundary derivative.")
    return profile / response


def fair_aircraft_seam_tangents(
    points: Mapping[str, Any],
    geometry: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    *,
    width: float = 0.35,
    strength: Any = 1.0,
    xp: Any = None,
) -> dict[str, Any]:
    """Reduce transverse derivative mismatch without changing declared seam nodes.

    Width is the fraction of each patch's local transverse parameter occupied
    by the correction. Strength=1 matches the discrete derivatives exactly;
    strength=0 leaves coordinates unchanged. C0 closure is a precondition,
    not enforced here. Strength must lie in [0, 1]; traced values are the
    caller's responsibility. Only one C1-required seam per patch is supported.
    """
    width = float(width)
    if not np.isfinite(width) or not 0.0 < width <= 1.0:
        raise ValueError("width must be in (0, 1].")
    if xp is None:
        xp = np
    if xp is np:
        strength = float(strength)
        if not np.isfinite(strength) or not 0.0 <= strength <= 1.0:
            raise ValueError("strength must be in [0, 1].")
    validated = _validated_seams(geometry, seams, reject_shared_nodes=False)
    if not isinstance(points, Mapping) or set(points) != set(geometry.patch_ids):
        raise ValueError("points must contain exactly the geometry patch IDs.")
    output = {}
    for patch_id in geometry.patch_ids:
        array = xp.asarray(points[patch_id])
        if array.shape != geometry.patches[patch_id].surface.points.shape:
            raise ValueError(f"Invalid point shape for {patch_id}.")
        if not np.issubdtype(array.dtype, np.floating):
            array = array.astype(float)
        output[patch_id] = array

    boundaries = {}
    for seam in validated:
        for patch_id, edge in ((seam.patch_a, seam.edge_a), (seam.patch_b, seam.edge_b)):
            shape = geometry.patches[patch_id].surface.points.shape
            boundaries.setdefault(patch_id, set()).update(_edge_node_indices(shape, edge))

    plans = {}
    for seam in validated:
        if not seam.c1_required:
            continue
        for patch_id, edge in ((seam.patch_a, seam.edge_a), (seam.patch_b, seam.edge_b)):
            if patch_id in plans:
                raise ValueError("Fairing supports only one C1-required seam per patch.")
            surface = geometry.patches[patch_id].surface
            span_edge = edge.startswith("span_")
            grid = surface.span_eta if span_edge else surface.curve_eta
            profile = _fairing_profile(grid, edge, width)
            active = np.flatnonzero(profile)
            n_span, n_curve = surface.points.shape[:2]
            nodes = ({(int(i), j) for i in active for j in range(n_curve)}
                     if span_edge else
                     {(i, int(j)) for j in active for i in range(n_span)})
            if nodes & boundaries[patch_id]:
                raise ValueError("Fairing would move nodes on another declared seam.")
            plans[patch_id] = (profile, span_edge)

    for seam in validated:
        if not seam.c1_required:
            continue
        _, _, a, b = _seam_derivative_pairs(output, geometry, seam, xp)
        delta = 0.5 * strength * (b - a)
        da = delta * seam.transverse_scale_a / _edge_end_sign(seam.edge_a)
        db = -delta * seam.transverse_scale_b / _edge_start_sign(seam.edge_b)
        if seam.reverse_b:
            db = db[::-1, :]
        for patch_id, derivative in ((seam.patch_a, da), (seam.patch_b, db)):
            profile, span_edge = plans[patch_id]
            profile = xp.asarray(profile, dtype=output[patch_id].dtype)
            correction = (profile[:, None, None] * derivative[None, :, :]
                          if span_edge else
                          profile[None, :, None] * derivative[:, None, :])
            output[patch_id] = output[patch_id] + correction
    return output


def endpoint_preserving_faired_morph_points(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    seams: Mapping[str, PatchSeam],
    alpha: Any,
    *,
    width: float = 0.35,
    xp: Any = None,
) -> dict[str, Any]:
    """Morph with a quartic fairing envelope 16*alpha^2*(1-alpha)^2.

    Both endpoints and their morph derivatives are preserved. The original
    endpoints must already share closed seams (within numerical tolerance).
    Full C1 matching is targeted at alpha=0.5 only; a non-C1 endpoint cannot
    simultaneously be preserved and made C1. Seam scales are static metadata
    for a traced evaluation. For native host evaluations, supply the scales
    appropriate to each morph fraction.
    """
    if xp is None:
        xp = np
    if xp is np:
        alpha = float(alpha)
        if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must lie in [0, 1].")
    validated = _validated_seams(aircraft_a, seams, reject_shared_nodes=False)
    for aircraft in (aircraft_a, aircraft_b):
        for seam in validated:
            a = _edge_points(aircraft.patches[seam.patch_a].surface.points, seam.edge_a)
            b = _edge_points(aircraft.patches[seam.patch_b].surface.points, seam.edge_b)
            if seam.reverse_b:
                b = b[::-1, :]
            scale = np.linalg.norm(np.ptp(np.concatenate((a, b)), axis=0))
            if np.max(np.linalg.norm(a-b, axis=-1)) > 1e-8 * scale:
                raise ValueError("Endpoint-preserving fairing requires C0-closed endpoints.")
    points = morph_aircraft_points(aircraft_a, aircraft_b, alpha, xp=xp)
    strength = 16.0 * alpha**2 * (1.0-alpha)**2
    return fair_aircraft_seam_tangents(
        points, aircraft_a, seams, width=width, strength=strength, xp=xp
    )
