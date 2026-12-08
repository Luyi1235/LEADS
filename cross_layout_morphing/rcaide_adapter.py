"""Adapters between the project-owned section representation and RCAIDE.

The adapter deliberately creates a fixed number of RCAIDE wing segments.
That keeps the segment topology and the shape of ``wing_lattice_inputs``
constant, which is required by RCAIDE's compiled JAX VLM path.
"""
from __future__ import annotations

from typing import Any, Sequence

from .geometry import (
    WingLayout,
    array_namespace,
    mean_aerodynamic_chord,
    planform_area,
    validate_layout,
)


def to_rcaide_wing(
    layout: WingLayout,
    *,
    tag: str = "cross_layout_wing",
    airfoils: Sequence[Any] | None = None,
):
    """Create an RCAIDE ``Main_Wing`` with one segment per canonical section.

    RCAIDE must be importable (normally from the pinned upstream submodule).
    If ``airfoils`` is supplied, it must contain one RCAIDE airfoil object per
    section.  Airfoil morphing and control-surface morphing are not yet part of
    this adapter; supplied airfoils are held fixed across a morphing family.
    """

    validate_layout(layout)
    try:
        from RCAIDE.Library.Components.Wings.Main_Wing import Main_Wing
        from RCAIDE.Library.Components.Wings.Segments.Segment import Segment
    except ImportError as exc:  # pragma: no cover - requires upstream RCAIDE
        raise RuntimeError(
            "RCAIDE is not importable. Initialize the pinned upstream submodule "
            "and install the RCAIDE package before using this adapter."
        ) from exc

    n_sections = len(layout.sections.eta)
    if airfoils is not None and len(airfoils) != n_sections:
        raise ValueError("airfoils must contain exactly one entry per canonical section")

    wing = Main_Wing()
    wing.tag = tag
    for i in range(n_sections):
        segment = Segment()
        segment.tag = f"cross_layout_section_{i:02d}"
        if airfoils is not None:
            segment.airfoil = airfoils[i]
        wing.append_segment(segment)

    return update_rcaide_wing(wing, layout, validate=False)


def update_rcaide_wing(wing: Any, layout: WingLayout, *, validate: bool = True):
    """Write a morphed layout into an existing, fixed-topology RCAIDE wing.

    The number of RCAIDE segments must equal the number of canonical sections.
    The operation only updates numeric geometry fields; it does not add/remove
    segments, change airfoil objects, or change control-surface topology.

    ``validate=False`` is intended for repeated updates with JAX arrays after
    the source layouts have already been validated and canonicalized.
    """

    if validate:
        validate_layout(layout)

    sections = layout.sections
    eta = sections.eta
    chord = sections.chord
    x_le = sections.leading_edge_x
    z_le = sections.leading_edge_z
    twist = sections.twist
    thickness = sections.thickness_to_chord
    xp = array_namespace(layout.span, eta, chord, x_le, z_le, twist, thickness, layout.origin)

    segments = list(wing.segments)
    n_sections = len(eta)
    if len(segments) != n_sections:
        raise ValueError(
            f"RCAIDE wing has {len(segments)} segments but layout has {n_sections}; "
            "changing segment count would change VLM topology"
        )

    eta = xp.asarray(eta)
    chord = xp.asarray(chord)
    x_le = xp.asarray(x_le)
    z_le = xp.asarray(z_le)
    twist = xp.asarray(twist)
    thickness = xp.asarray(thickness)
    span = xp.asarray(layout.span)
    origin = xp.reshape(xp.asarray(layout.origin), (1, 3))

    semispan = span / (2.0 if layout.symmetric else 1.0)
    delta_y = semispan * xp.diff(eta)
    sweep = xp.arctan2(xp.diff(x_le), delta_y)
    dihedral = xp.arctan2(xp.diff(z_le), delta_y)
    # The tip segment is never the inboard segment of a lattice station, but
    # keeping its values finite makes the parameter vector well behaved.
    sweep = xp.concatenate((sweep, sweep[-1:]))
    dihedral = xp.concatenate((dihedral, dihedral[-1:]))
    span_coordinates = semispan * eta

    for i, segment in enumerate(segments):
        segment.percent_span_location = eta[i]
        segment.root_chord_percent = chord[i] / chord[0]
        segment.twist = twist[i]
        segment.thickness_to_chord = thickness[i]
        segment.sweeps.leading_edge = sweep[i]
        segment.sweeps.quarter_chord = None
        segment.dihedral_outboard = dihedral[i]
        if layout.vertical:
            # RCAIDE's vertical-wing convention stores the local cross-plane
            # offset in origin[1] and spanwise position in origin[2].
            segment.origin = [[x_le[i], z_le[i], span_coordinates[i]]]
        else:
            segment.origin = [[x_le[i], span_coordinates[i], z_le[i]]]

    area = planform_area(layout)
    mac = mean_aerodynamic_chord(layout)
    qtr_x = x_le + 0.25 * chord
    leading_edge_sweep = xp.arctan2(x_le[-1] - x_le[0], semispan)
    quarter_chord_sweep = xp.arctan2(qtr_x[-1] - qtr_x[0], semispan)
    mean_dihedral = xp.arctan2(z_le[-1] - z_le[0], semispan)

    segment_area = span * xp.diff(eta) * (chord[:-1] + chord[1:]) * 0.5
    mean_tc = xp.sum(segment_area * (thickness[:-1] + thickness[1:]) * 0.5) / area
    segment_mid_x = (x_le[:-1] + x_le[1:]) * 0.5 + 0.25 * (chord[:-1] + chord[1:]) * 0.5
    segment_mid_z = (z_le[:-1] + z_le[1:]) * 0.5
    segment_mid_eta = (eta[:-1] + eta[1:]) * 0.5
    weights = segment_area / area
    x_ac = xp.sum(weights * segment_mid_x)
    z_ac = xp.sum(weights * segment_mid_z)
    span_ac = semispan * xp.sum(weights * segment_mid_eta)
    if layout.vertical:
        aerodynamic_center = xp.stack(
            (origin[0, 0] + x_ac, origin[0, 1] + z_ac, origin[0, 2] + span_ac)
        )
    else:
        y_ac = origin[0, 1] if layout.symmetric else origin[0, 1] + span_ac
        aerodynamic_center = xp.stack(
            (origin[0, 0] + x_ac, y_ac, origin[0, 2] + z_ac)
        )

    # Populate the fields used by RCAIDE's VLM and common planform routines.
    wing.origin = origin
    wing.xz_plane_symmetric = bool(layout.symmetric)
    wing.xy_plane_symmetric = False
    wing.yz_plane_symmetric = False
    wing.vertical = bool(layout.vertical)
    wing.spans.projected = span
    wing.spans.total = (2.0 if layout.symmetric else 1.0) * xp.sum(
        xp.sqrt(delta_y**2 + xp.diff(z_le) ** 2)
    )
    wing.chords.root = chord[0]
    wing.chords.tip = chord[-1]
    wing.chords.mean_geometric = area / span
    wing.chords.mean_aerodynamic = mac
    wing.areas.reference = area
    wing.areas.projected = area
    wing.areas.planform = area
    wing.areas.exposed = area
    wing.areas.front_projected = area * mean_tc
    wing.aspect_ratio = span**2 / area
    wing.taper = chord[-1] / chord[0]
    wing.sweeps.leading_edge = leading_edge_sweep
    wing.sweeps.quarter_chord = quarter_chord_sweep
    wing.dihedral = mean_dihedral
    wing.twists.root = twist[0]
    wing.twists.tip = twist[-1]
    wing.thickness_to_chord = mean_tc
    wing.aerodynamic_center = aerodynamic_center
    wing.total_length = xp.tan(leading_edge_sweep) * semispan + chord[-1]
    wing.segments_from_planform = False
    return wing
