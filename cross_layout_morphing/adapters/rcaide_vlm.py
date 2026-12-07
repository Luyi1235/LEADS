"""RCAIDE VLM wing-lattice import adapter.

The adapter converts RCAIDE's fixed wing-lattice station layout into a
SectionedSurface containing the same three-dimensional camber-line nodes
used by the VLM wing generator. It is an aerodynamic lattice representation,
not a full-thickness outer-mold-line surface.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..geometry.sections import SectionedSurface


def _spanwise_station_coordinates(
    span: float,
    n_spanwise_panels: int,
    cosine_spacing: bool,
) -> np.ndarray:
    """Match RCAIDE's VLM spanwise_stations convention."""
    if cosine_spacing:
        n = np.linspace(n_spanwise_panels + 1, 0, n_spanwise_panels + 1)
        theta = n * (np.pi / 2.0) / (n_spanwise_panels + 1)
        return span * np.cos(theta)
    return np.linspace(0.0, span, n_spanwise_panels + 1)


def _native_control_surface_helpers():
    """Load RCAIDE's own control-surface span and hinge-rotation routines."""
    try:
        from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_wing_vortex_distribution import (
            apply_control_surface_deflections,
            span_coverage,
        )
    except ImportError as error:
        raise ImportError(
            "RCAIDE is required to apply native control-surface geometry."
        ) from error
    return apply_control_surface_deflections, span_coverage


def _station_control_surfaces(station):
    value = getattr(station, "control_surfaces", ())
    return () if value is None else value


def _wing_layout_to_sectioned_surface(
    wing: Any,
    layout: Any,
    station_coordinates: np.ndarray,
    *,
    side: str,
    name: str,
) -> SectionedSurface:
    """Convert a precomputed RCAIDE layout to global camber-line coordinates."""
    if side not in ("positive", "negative"):
        raise ValueError("side must be either 'positive' or 'negative'.")

    xz_symmetric = bool(getattr(wing, "xz_plane_symmetric", False))
    if side == "negative" and not xz_symmetric:
        raise ValueError(
            "A negative-side patch can only be extracted from an xz-symmetric wing."
        )
    if bool(getattr(wing, "yz_plane_symmetric", False)) or bool(
        getattr(wing, "xy_plane_symmetric", False)
    ):
        raise NotImplementedError(
            "This adapter currently supports xz-plane symmetry only."
        )
    projected_span = float(wing.spans.projected)
    span = projected_span / 2.0 if xz_symmetric else projected_span
    if not np.isfinite(span) or span <= 0.0:
        raise ValueError("wing.spans.projected must be finite and positive.")

    stations = layout.stations
    station_coordinates = np.asarray(station_coordinates, dtype=float)
    if station_coordinates.ndim != 1 or station_coordinates.size != len(stations):
        raise ValueError(
            "station_coordinates must be one-dimensional and match layout.stations."
        )
    if len(stations) < 2:
        raise ValueError("The RCAIDE layout must contain at least two stations.")

    wing_origin = np.asarray(wing.origin, dtype=float).reshape(-1, 3)[0]
    segment_tags = list(wing.segments.keys())
    vertical = bool(getattr(wing, "vertical", False))
    side_sign = -1.0 if side == "negative" else 1.0

    first_station = stations[0]
    n_curve = np.asarray(first_station.airfoil_x).size
    if n_curve < 2:
        raise ValueError("Each VLM station must contain at least two camber-line points.")

    points = np.empty((len(stations), n_curve, 3), dtype=float)
    has_control_surfaces = any(
        len(_station_control_surfaces(station)) > 0
        for station in stations
    )
    if has_control_surfaces:
        apply_control_surface_deflections, span_coverage = (
            _native_control_surface_helpers()
        )

    for i_station, (station, delta_y) in enumerate(
        zip(stations, station_coordinates)
    ):
        segment_index = int(station.segment)
        if segment_index < 0 or segment_index + 1 >= len(segment_tags):
            raise ValueError(
                f"Station {i_station} references an invalid wing segment index."
            )

        inboard = wing.segments[segment_tags[segment_index]]
        outboard = wing.segments[segment_tags[segment_index + 1]]
        inboard_origin = np.asarray(inboard.origin, dtype=float).reshape(-1, 3)[0]

        segment_root_chord = (
            float(wing.chords.root) * float(inboard.root_chord_percent)
        )
        segment_tip_chord = (
            float(wing.chords.root) * float(outboard.root_chord_percent)
        )
        inboard_y = float(inboard.percent_span_location) * span
        outboard_y = float(outboard.percent_span_location) * span
        segment_span = outboard_y - inboard_y
        if not np.isfinite(segment_span) or segment_span <= 0.0:
            raise ValueError(
                f"Wing segment {segment_index} must have positive spanwise extent."
            )

        local_y = float(delta_y) - inboard_y
        local_fraction = local_y / segment_span
        local_chord = (
            segment_root_chord
            - (segment_root_chord - segment_tip_chord) * local_fraction
        )
        if not np.isfinite(local_chord) or local_chord <= 0.0:
            raise ValueError(
                f"Station {i_station} has a non-positive or non-finite local chord."
            )
        local_twist = (
            float(inboard.twist)
            - (float(inboard.twist) - float(outboard.twist)) * local_fraction
        )

        leading_edge_sweep = inboard.sweeps.leading_edge
        if leading_edge_sweep is None:
            raise ValueError(
                "RCAIDE wing_lattice_layout must be built before conversion so "
                "leading-edge sweep is available."
            )
        delta_x = inboard_origin[0] + np.tan(float(leading_edge_sweep)) * local_y
        dihedral = float(inboard.dihedral_outboard)
        vertical_offset = inboard_origin[1] if vertical else inboard_origin[2]
        delta_z = vertical_offset + np.tan(dihedral) * local_y

        airfoil_x = np.asarray(station.airfoil_x, dtype=float)
        airfoil_z = np.asarray(station.airfoil_z, dtype=float)
        if airfoil_x.shape != (n_curve,) or airfoil_z.shape != (n_curve,):
            raise ValueError("All VLM stations must have matching airfoil point counts.")
        if not np.all(np.isfinite(airfoil_x)) or not np.all(np.isfinite(airfoil_z)):
            raise ValueError("VLM airfoil coordinates must be finite.")

        airfoil_x_dim = airfoil_x * local_chord
        airfoil_z_dim = airfoil_z * local_chord
        deflections = []
        for moved in _station_control_surfaces(station):
            control_surface = wing.control_surfaces[moved.tag]
            coverage = span_coverage(
                control_surface.span_fraction_start,
                control_surface.span_fraction_end,
                station.span_fraction_start,
                station.span_fraction_end,
            )
            control_type = type(control_surface).__name__
            if control_type == "Aileron":
                angle = control_surface.deflection * side_sign
            elif control_type == "Rudder":
                angle = control_surface.deflection * (
                    side_sign if xz_symmetric else 1.0
                )
            elif control_type in ("Flaperon", "Elevon", "Ruddervator"):
                angle = (
                    control_surface.deflection
                    + getattr(control_surface, "secondary_deflection", 0.0)
                    * side_sign
                )
            else:
                angle = control_surface.deflection
            deflections.append((
                angle * coverage,
                control_surface.chord_fraction,
                moved.leading_edge,
                moved.fixed_points,
            ))
        if deflections:
            airfoil_x_deflected, airfoil_z_deflected = (
                apply_control_surface_deflections(
                    airfoil_x_dim, airfoil_z_dim, deflections
                )
            )
        else:
            airfoil_x_deflected = airfoil_x_dim
            airfoil_z_deflected = airfoil_z_dim

        x_before_twist = delta_x + airfoil_x_deflected
        z_before_twist = delta_z + airfoil_z_deflected
        x_local = (
            delta_x
            + np.cos(local_twist) * (x_before_twist - delta_x)
            + np.sin(local_twist) * (z_before_twist - delta_z)
        )
        z_local = (
            delta_z
            - np.sin(local_twist) * (x_before_twist - delta_x)
            + np.cos(local_twist) * (z_before_twist - delta_z)
        )

        if vertical:
            # RCAIDE mirrors both the local section height and the component
            # origin for an xz-symmetric vertical surface. The span coordinate
            # remains the global Z direction.
            y_global = side_sign * (z_local + wing_origin[1])
            z_global = float(delta_y) + wing_origin[2]
        else:
            # RCAIDE mirrors the local span coordinate and component-origin
            # offset together for the negative xz-symmetric side.
            y_global = side_sign * (float(delta_y) + wing_origin[1])
            z_global = z_local + wing_origin[2]

        points[i_station, :, 0] = x_local + wing_origin[0]
        points[i_station, :, 1] = y_global
        points[i_station, :, 2] = z_global

    span_eta = station_coordinates / span
    curve_eta = np.linspace(0.0, 1.0, n_curve)
    return SectionedSurface(
        span_eta=span_eta,
        curve_eta=curve_eta,
        points=points,
        name=name,
    )


def rcaide_wing_to_sectioned_surface(
    wing: Any,
    n_spanwise_panels: int,
    n_chordwise_panels: int,
    *,
    cosine_spacing: bool = True,
    side: str = "positive",
    layout: Any | None = None,
    name: str | None = None,
) -> SectionedSurface:
    """Import one side of an RCAIDE wing as a VLM camber-line surface.

    If layout is omitted, RCAIDE's native wing_lattice_layout is imported and
    used to establish the station airfoil coordinates. Native control-surface
    deflections stored on the wing are applied to each station using RCAIDE's
    own span-coverage and hinge-rotation routines. The resulting SectionedSurface
    uses the same spanwise and chordwise node counts as the requested VLM lattice.

    This is a static geometry import: control-surface deflections must be
    ordinary numeric values when the layout is built. Dynamic JAX control
    deflection design variables are handled by a separate geometry-mode path.
    This is not a full-thickness wing skin or a fuselage/BWB body-surface importer.
    """
    if isinstance(n_spanwise_panels, bool) or int(n_spanwise_panels) != n_spanwise_panels:
        raise ValueError("n_spanwise_panels must be a positive integer.")
    if isinstance(n_chordwise_panels, bool) or int(n_chordwise_panels) != n_chordwise_panels:
        raise ValueError("n_chordwise_panels must be a positive integer.")
    n_spanwise_panels = int(n_spanwise_panels)
    n_chordwise_panels = int(n_chordwise_panels)
    if n_spanwise_panels < 1 or n_chordwise_panels < 1:
        raise ValueError("VLM panel counts must be positive.")
    if side not in ("positive", "negative"):
        raise ValueError("side must be either 'positive' or 'negative'.")

    xz_symmetric = bool(getattr(wing, "xz_plane_symmetric", False))
    if side == "negative" and not xz_symmetric:
        raise ValueError(
            "A negative-side patch can only be extracted from an xz-symmetric wing."
        )

    projected_span = float(wing.spans.projected)
    span = projected_span / 2.0 if xz_symmetric else projected_span
    station_coordinates = _spanwise_station_coordinates(
        span, n_spanwise_panels, bool(cosine_spacing)
    )

    if layout is None:
        try:
            from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_wing_vortex_distribution import (
                wing_lattice_layout,
            )
        except ImportError as error:
            raise ImportError(
                "RCAIDE is required when layout is not supplied. Install the "
                "pinned RCAIDE submodule or pass a precomputed wing_lattice_layout."
            ) from error
        layout = wing_lattice_layout(
            wing,
            n_chordwise_panels,
            n_spanwise_panels,
            bool(cosine_spacing),
        )

    if len(layout.stations) != n_spanwise_panels + 1:
        raise ValueError(
            "The supplied layout station count does not match n_spanwise_panels."
        )

    surface_name = name or f"{getattr(wing, 'tag', 'wing')}_{side}_vlm_camber"
    return _wing_layout_to_sectioned_surface(
        wing,
        layout,
        station_coordinates,
        side=side,
        name=surface_name,
    )

