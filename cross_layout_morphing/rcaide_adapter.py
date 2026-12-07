"""Adapters between RCAIDE wing objects and canonical section layouts."""
from __future__ import annotations

from typing import Any
import numpy as np

from .sections import SectionLayout, assert_geometry_valid, make_section_layout


def from_rcaide_wing(
    wing: Any, *, eta: Any, xi: Any, min_chord_ratio: float = 1e-4
) -> SectionLayout:
    """Convert a clean RCAIDE horizontal wing to the fixed-grid section form.

    Uses RCAIDE's own airfoil interpolation and segment-sweep conversion
    functions. RCAIDE is imported lazily so the NumPy/JAX kernel is standalone.
    Moving control surfaces, vertical tails and non-standard symmetry are not
    included in this first adapter milestone.
    """
    if bool(getattr(wing, "vertical", False)):
        raise NotImplementedError("only horizontal wings are supported in this milestone")
    if bool(getattr(wing, "yz_plane_symmetric", False)) or bool(getattr(wing, "xy_plane_symmetric", False)):
        raise NotImplementedError("only standard XZ-plane symmetry is supported")
    control_surfaces = getattr(wing, "control_surfaces", None)
    if control_surfaces is not None and len(list(control_surfaces)) > 0:
        raise NotImplementedError("moving control surfaces are not represented in this milestone")

    try:
        from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_wing_vortex_distribution import (
            airfoil_points_at, interpolated_airfoil_points,
        )
        from RCAIDE.Library.Methods.Geometry.Planform.convert_sweep import convert_sweep_segments
    except ImportError as exc:  # pragma: no cover - external submodule dependency
        raise ImportError("from_rcaide_wing requires the pinned RCAIDE_LEADS package") from exc
    eta, xi = np.asarray(eta, dtype=float), np.asarray(xi, dtype=float)
    if eta.ndim != 1 or xi.ndim != 1 or eta.size < 2 or xi.size < 2:
        raise ValueError("eta and xi must be 1-D grids with at least two points")
    if not np.all(np.diff(eta) > 0.0) or not np.all(np.diff(xi) > 0.0):
        raise ValueError("eta and xi must be strictly increasing")
    if eta[0] < 0.0 or eta[-1] > 1.0 or xi[0] < 0.0 or xi[-1] > 1.0:
        raise ValueError("eta and xi must lie in [0, 1]")

    segments = list(wing.segments)
    if len(segments) < 2:
        raise ValueError("an RCAIDE wing must contain at least two segments")
    segment_eta = np.asarray([float(s.percent_span_location) for s in segments])
    if not np.all(np.diff(segment_eta) > 0.0):
        raise ValueError("RCAIDE segment locations must be strictly increasing")
    if not np.isclose(segment_eta[0], 0.0) or not np.isclose(segment_eta[-1], 1.0):
        raise ValueError("RCAIDE segments must cover normalized span [0, 1]")

    projected_span = float(wing.spans.projected)
    symmetric = bool(getattr(wing, "xz_plane_symmetric", False))
    span = projected_span / 2.0 if symmetric else projected_span
    root_chord = float(wing.chords.root)
    if span <= 0.0 or root_chord <= 0.0:
        raise ValueError("wing projected span and root chord must be positive")
    origin = np.asarray(wing.origin, dtype=float).reshape(-1, 3)[0]

    chord_ratio = np.empty(eta.size)
    leading_edge_x = np.empty(eta.size)
    leading_edge_z = np.empty(eta.size)
    twist = np.empty(eta.size)
    camber = np.empty((eta.size, xi.size))
    airfoil_cache: dict[int, Any] = {}

    for i, eta_i in enumerate(eta):
        # Match RCAIDE: a station exactly at a segment break belongs inboard.
        j = min(int(np.searchsorted(segment_eta[1:], eta_i, side="left")), len(segments) - 2)
        a, b = segments[j], segments[j + 1]
        eta_a, eta_b = float(a.percent_span_location), float(b.percent_span_location)
        local_fraction = (eta_i - eta_a) / (eta_b - eta_a)
        local_y = (eta_i - eta_a) * span
        if (eta_b - eta_a) * span <= 0.0:
            raise ValueError(f"segment {j} has non-positive span")

        chord_ratio[i] = float(a.root_chord_percent) + local_fraction * (
            float(b.root_chord_percent) - float(a.root_chord_percent)
        )
        twist[i] = float(a.twist) + local_fraction * (float(b.twist) - float(a.twist))

        sweep = a.sweeps.leading_edge
        if sweep is None:
            quarter_sweep = a.sweeps.quarter_chord
            if quarter_sweep is None:
                raise ValueError(f"segment {j} must define a leading-edge or quarter-chord sweep")
            sweep = convert_sweep_segments(
                quarter_sweep, a, b, wing,
                old_ref_chord_fraction=0.25, new_ref_chord_fraction=0.0,
            )
        seg_origin = np.asarray(getattr(a, "origin", [[0.0, 0.0, 0.0]]), dtype=float).reshape(-1, 3)[0]
        leading_edge_x[i] = (seg_origin[0] + np.tan(float(sweep)) * local_y) / span
        leading_edge_z[i] = (
            seg_origin[2] + np.tan(float(a.dihedral_outboard)) * local_y
        ) / span

        if j not in airfoil_cache:
            airfoil_cache[j] = interpolated_airfoil_points(a, b, xi.size)
        x_airfoil, z_camber = airfoil_points_at(airfoil_cache[j], local_fraction, xi.size)
        x_airfoil, z_camber = np.asarray(x_airfoil, dtype=float), np.asarray(z_camber, dtype=float)
        order = np.argsort(x_airfoil, kind="stable")
        x_airfoil, z_camber = x_airfoil[order], z_camber[order]
        x_unique, indices = np.unique(x_airfoil, return_index=True)
        if x_unique.size < 2:
            raise ValueError(f"degenerate airfoil camber grid at eta={eta_i:g}")
        camber[i] = np.interp(xi, x_unique, z_camber[indices])

    layout = make_section_layout(
        span=span, root_chord=root_chord, origin=origin, eta=eta, xi=xi,
        chord_ratio=chord_ratio, leading_edge_x=leading_edge_x,
        leading_edge_z=leading_edge_z, twist=twist, camber=camber, validate=False,
    )
    assert_geometry_valid(layout, min_chord_ratio=min_chord_ratio)
    return layout
