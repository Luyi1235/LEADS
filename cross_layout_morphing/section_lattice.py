"""Build and inject fixed-topology section geometry into RCAIDE VLM lattices.

The numerical mesh builder is NumPy/JAX compatible. RCAIDE objects and its
post-processing functions are imported lazily by the injection adapter.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .sections import SectionLayout, _namespace, surface_mesh


PANEL_FIELDS = (
    "XA1", "YA1", "ZA1", "XA2", "YA2", "ZA2",
    "XB1", "YB1", "ZB1", "XB2", "YB2", "ZB2",
    "XAH", "YAH", "ZAH", "XBH", "YBH", "ZBH", "XCH", "YCH", "ZCH",
    "XAC", "YAC", "ZAC", "XBC", "YBC", "ZBC",
    "XC", "YC", "ZC",
)
NODE_FIELDS = ("X", "Y", "Z")
STRIP_FIELDS = ("CS", "DY")


def validate_section_layout_for_vlm(
    layout: SectionLayout,
    *,
    n_spanwise_panels: int | None = None,
    n_chordwise_panels: int | None = None,
    atol: float = 1e-10,
) -> None:
    """Validate the static grid contract required by RCAIDE's current VLM.

    RCAIDE's VLM post-processing supports arbitrary spanwise station spacing,
    but its chordwise force reconstruction assumes equal chordwise panel
    fractions. Validate this once on host arrays before a JAX trace. During a
    trace, shapes are still checked but tracer values are not converted to NumPy.
    """
    if layout.eta.ndim != 1 or layout.xi.ndim != 1:
        raise ValueError("eta and xi must be one-dimensional")
    if layout.eta.shape[0] < 2 or layout.xi.shape[0] < 2:
        raise ValueError("eta and xi need at least two stations")
    if n_spanwise_panels is not None and layout.eta.shape[0] != n_spanwise_panels + 1:
        raise ValueError(
            f"eta has {layout.eta.shape[0] - 1} panels; RCAIDE lattice requires {n_spanwise_panels}"
        )
    if n_chordwise_panels is not None and layout.xi.shape[0] != n_chordwise_panels + 1:
        raise ValueError(
            f"xi has {layout.xi.shape[0] - 1} panels; RCAIDE lattice requires {n_chordwise_panels}"
        )

    if hasattr(layout.eta, "aval") or hasattr(layout.xi, "aval"):
        return

    eta = np.asarray(layout.eta, dtype=float)
    xi = np.asarray(layout.xi, dtype=float)
    if not np.all(np.isfinite(eta)) or not np.all(np.diff(eta) > 0.0):
        raise ValueError("eta must be finite and strictly increasing")
    if not np.all(np.isfinite(xi)) or not np.all(np.diff(xi) > 0.0):
        raise ValueError("xi must be finite and strictly increasing")
    if not np.isclose(eta[0], 0.0, atol=atol) or not np.isclose(eta[-1], 1.0, atol=atol):
        raise ValueError("eta must span [0, 1]")
    if not np.isclose(xi[0], 0.0, atol=atol) or not np.isclose(xi[-1], 1.0, atol=atol):
        raise ValueError("xi must span [0, 1]")
    increments = np.diff(xi)
    if not np.allclose(increments, increments[0], rtol=0.0, atol=atol):
        raise ValueError(
            "RCAIDE VLM currently assumes equal chordwise panel fractions; xi must be uniform"
        )


def section_mesh_fields(
    layout: SectionLayout,
    *,
    symmetric: bool = False,
    xp: Any = None,
) -> dict[str, Any]:
    """Return RCAIDE panel, node and strip coordinates for one section layout.

    Output ordering matches generate_wing_vortex_distribution: positive-y
    surface first, mirrored negative-y surface second. The returned fields are
    one-dimensional (one value per panel/node/strip), ready to replace the
    corresponding slices in a one-case RCAIDE vortex distribution.
    """
    validate_section_layout_for_vlm(layout)
    xp = _namespace(layout.span, layout.eta, layout.camber, xp=xp)
    mesh = surface_mesh(layout, xp=xp)
    origin = xp.asarray(layout.origin, dtype=float)
    chord = xp.asarray(layout.root_chord, dtype=float) * xp.asarray(layout.chord_ratio, dtype=float)
    span = xp.asarray(layout.span, dtype=float)
    eta = xp.asarray(layout.eta, dtype=float)

    panel_parts = {name: [] for name in PANEL_FIELDS}
    node_parts = {name: [] for name in NODE_FIELDS}
    strip_parts = {name: [] for name in STRIP_FIELDS}
    area_parts = []

    side_signs = (1, -1) if symmetric else (1,)
    for side_sign in side_signs:
        if side_sign == 1:
            side_mesh = mesh
        else:
            # RCAIDE reflects both the local span coordinate and wing-origin
            # offset about the aircraft XZ plane (global y = 0).
            side_mesh = xp.stack(
                (mesh[..., 0], -mesh[..., 1], mesh[..., 2]),
                axis=-1,
            )

        bound = side_mesh[:, :-1, :] + 0.25 * (side_mesh[:, 1:, :] - side_mesh[:, :-1, :])
        control = side_mesh[:, :-1, :] + 0.75 * (side_mesh[:, 1:, :] - side_mesh[:, :-1, :])

        xa1 = side_mesh[:-1, :-1, :]
        xa2 = side_mesh[:-1, 1:, :]
        xb1 = side_mesh[1:, :-1, :]
        xb2 = side_mesh[1:, 1:, :]
        xah, xbh = bound[:-1, :, :], bound[1:, :, :]
        xac, xbc = control[:-1, :, :], control[1:, :, :]
        xch = 0.5 * (xah + xbh)
        xc = 0.5 * (xac + xbc)

        point_sets = {
            "XA1": xa1, "XA2": xa2, "XB1": xb1, "XB2": xb2,
            "XAH": xah, "XBH": xbh, "XCH": xch,
            "XAC": xac, "XBC": xbc, "XC": xc,
        }
        for prefix, points in point_sets.items():
            for axis, coordinate in zip(("X", "Y", "Z"), range(3)):
                field = prefix.replace("X", axis, 1)
                if field in panel_parts:
                    panel_parts[field].append(xp.ravel(points[..., coordinate]))

        for axis, coordinate in zip(NODE_FIELDS, range(3)):
            node_parts[axis].append(xp.ravel(side_mesh[..., coordinate]))

        strip_parts["CS"].append(0.5 * (chord[:-1] + chord[1:]))
        strip_parts["DY"].append(span * xp.diff(eta))
        area_parts.append(xp.sum(0.5 * (chord[:-1] + chord[1:]) * span * xp.diff(eta)))

    fields: dict[str, Any] = {}
    for name, parts in panel_parts.items():
        fields[name] = xp.concatenate(parts, axis=0)
    for name, parts in node_parts.items():
        fields[name] = xp.concatenate(parts, axis=0)
    for name, parts in strip_parts.items():
        fields[name] = xp.concatenate(parts, axis=0)
    fields["wing_areas"] = xp.stack(area_parts)
    return fields


def section_reference_values(
    layout: SectionLayout,
    *,
    symmetric: bool = False,
    xp: Any = None,
) -> dict[str, Any]:
    """Compute planform reference area, span and mean aerodynamic chord.

    Chord is assumed piecewise linear between section stations. The integral of
    chord-squared is evaluated analytically for each linear segment.
    """
    xp = _namespace(layout.span, layout.eta, layout.chord_ratio, xp=xp)
    span = xp.asarray(layout.span, dtype=float)
    eta = xp.asarray(layout.eta, dtype=float)
    chord = xp.asarray(layout.root_chord, dtype=float) * xp.asarray(layout.chord_ratio, dtype=float)
    dy = span * xp.diff(eta)
    area_one_side = xp.sum(0.5 * (chord[:-1] + chord[1:]) * dy)
    integral_chord_squared = xp.sum(
        (chord[:-1] ** 2 + chord[:-1] * chord[1:] + chord[1:] ** 2) * dy / 3.0
    )
    multiplier = 2.0 if symmetric else 1.0
    return {
        "reference_area": multiplier * area_one_side,
        "reference_span": multiplier * span,
        "reference_chord": integral_chord_squared / area_one_side,
        "semi_span_area": area_one_side,
    }


def _first_case(value: Any, n_cases: int) -> Any:
    if hasattr(value, "shape") and len(value.shape) > 0 and value.shape[0] == n_cases:
        return value[0]
    return value


def _target_surface_slice(
    VD: Any,
    geometry: Any,
    wing_tag: str,
) -> tuple[Any, int, int, int, int, int, int, int, int, int, int]:
    """Return target wing and its panel/strip/node slices in RCAIDE ordering."""
    wings = list(geometry.wings)
    wing_index = next((i for i, wing in enumerate(wings) if wing.tag == wing_tag), None)
    if wing_index is None:
        raise KeyError(f"wing tag {wing_tag!r} was not found in geometry.wings")

    wing = wings[wing_index]
    if bool(getattr(wing, "vertical", False)):
        raise NotImplementedError("section lattice injection currently supports horizontal wings only")
    if bool(getattr(wing, "yz_plane_symmetric", False)) or bool(getattr(wing, "xy_plane_symmetric", False)):
        raise NotImplementedError("only standard XZ-plane symmetry is supported")
    controls = getattr(wing, "control_surfaces", None)
    if controls is not None and len(list(controls)) > 0:
        raise NotImplementedError("control surfaces must be absent from the target wing")

    n_sw = np.asarray(VD.n_sw)
    n_cw = np.asarray(VD.n_cw)
    n_sw = n_sw[0] if n_sw.ndim > 1 else n_sw
    n_cw = n_cw[0] if n_cw.ndim > 1 else n_cw

    surface_start = sum(2 if bool(getattr(item, "xz_plane_symmetric", False)) else 1 for item in wings[:wing_index])
    side_count = 2 if bool(getattr(wing, "xz_plane_symmetric", False)) else 1
    surface_end = surface_start + side_count
    if surface_end > len(n_sw) or surface_end > len(n_cw):
        raise ValueError("vortex distribution surface metadata does not match geometry.wings")

    n_sw_target = int(n_sw[surface_start])
    n_cw_target = int(n_cw[surface_start])
    if not np.all(n_sw[surface_start:surface_end] == n_sw_target):
        raise ValueError("mirrored wing sides have inconsistent spanwise discretization")
    if not np.all(n_cw[surface_start:surface_end] == n_cw_target):
        raise ValueError("mirrored wing sides have inconsistent chordwise discretization")

    panel_start = int(np.sum(n_sw[:surface_start] * n_cw[:surface_start]))
    panel_end = panel_start + int(np.sum(n_sw[surface_start:surface_end] * n_cw[surface_start:surface_end]))
    strip_start = int(np.sum(n_sw[:surface_start]))
    strip_end = strip_start + int(np.sum(n_sw[surface_start:surface_end]))
    node_start = int(np.sum((n_sw[:surface_start] + 1) * (n_cw[:surface_start] + 1)))
    node_end = node_start + int(np.sum((n_sw[surface_start:surface_end] + 1) * (n_cw[surface_start:surface_end] + 1)))
    return wing, surface_start, surface_end, panel_start, panel_end, strip_start, strip_end, node_start, node_end, n_sw_target, n_cw_target


def inject_section_layouts_into_vortex_distribution(
    VD: Any,
    geometry: Any,
    section_layouts: Mapping[str, SectionLayout],
    settings: Any,
) -> Any:
    """Replace selected wing coordinates in an assembled RCAIDE VLM lattice.

    VD must be the result of RCAIDE generate_vortex_distribution (therefore it
    has a leading flow-case dimension). The original lattice topology and
    metadata are retained. Geometry-dependent panel quantities are recomputed
    once on a one-case lattice and then broadcast back to all flow cases.
    """
    if not section_layouts:
        return VD

    try:
        from RCAIDE.Framework.Core import Data
        from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution import (
            assemble_vortex_distribution,
        )
        from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.postprocess_vortex_distribution import (
            postprocess_vortex_distribution,
        )
    except ImportError as exc:  # pragma: no cover - external submodule dependency
        raise ImportError("section lattice injection requires the pinned RCAIDE_LEADS package") from exc

    n_cases = int(VD.XA1.shape[0])
    one = Data()
    for key in VD.keys():
        one[key] = _first_case(VD[key], n_cases)

    xp = _namespace(*[value for layout in section_layouts.values() for value in layout])
    for wing_tag, layout in section_layouts.items():
        (
            wing, surface_start, surface_end, panel_start, panel_end,
            strip_start, strip_end, node_start, node_end, n_sw, n_cw,
        ) = _target_surface_slice(VD, geometry, wing_tag)
        validate_section_layout_for_vlm(
            layout, n_spanwise_panels=n_sw, n_chordwise_panels=n_cw
        )
        symmetric = bool(getattr(wing, "xz_plane_symmetric", False))
        fields = section_mesh_fields(layout, symmetric=symmetric, xp=xp)

        expected_panels = panel_end - panel_start
        expected_strips = strip_end - strip_start
        expected_nodes = node_end - node_start
        if fields["XA1"].shape[0] != expected_panels:
            raise ValueError("section mesh panel count does not match RCAIDE lattice topology")
        if fields["CS"].shape[0] != expected_strips:
            raise ValueError("section mesh strip count does not match RCAIDE lattice topology")
        if fields["X"].shape[0] != expected_nodes:
            raise ValueError("section mesh node count does not match RCAIDE lattice topology")

        for name in PANEL_FIELDS:
            one[name] = xp.concatenate(
                (one[name][:panel_start], fields[name], one[name][panel_end:]), axis=0
            )
        for name in NODE_FIELDS:
            one[name] = xp.concatenate(
                (one[name][:node_start], fields[name], one[name][node_end:]), axis=0
            )
        for name in STRIP_FIELDS:
            one[name] = xp.concatenate(
                (one[name][:strip_start], fields[name], one[name][strip_end:]), axis=0
            )
        one.wing_areas = xp.concatenate(
            (one.wing_areas[:surface_start], fields["wing_areas"], one.wing_areas[surface_end:]),
            axis=0,
        )

    one = postprocess_vortex_distribution(one, settings)
    return assemble_vortex_distribution(one, n_cases)


def generate_vortex_distribution_from_sections(
    conditions: Any,
    settings: Any,
    geometry: Any,
    section_layouts: Mapping[str, SectionLayout],
    *,
    layouts: Mapping[str, Any] | None = None,
) -> Any:
    """Generate the normal RCAIDE lattice, then inject one or more section fields.

    For JAX-traced RCAIDE planform inputs, pass the static NumPy layouts created
    by wing_lattice_layout. SectionLayout values may then be JAX arguments to a
    jitted closure, while RCAIDE's surface/strip topology remains fixed.
    """
    try:
        from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution import (
            generate_vortex_distribution,
        )
    except ImportError as exc:  # pragma: no cover - external submodule dependency
        raise ImportError("section lattice generation requires the pinned RCAIDE_LEADS package") from exc

    base = generate_vortex_distribution(conditions, settings, geometry, layouts)
    return inject_section_layouts_into_vortex_distribution(
        base, geometry, section_layouts, settings
    )



def section_lattice_fields(
    VD: Any,
    geometry: Any,
    section_layouts: Mapping[str, SectionLayout],
    settings: Any,
    *,
    field_names: tuple[str, ...] | None = None,
) -> tuple[Any, ...]:
    """Return the dynamic RCAIDE VLM fields as a JAX-friendly tuple.

    The default field order is RCAIDE VLM.LATTICE_FIELDS, exactly the order
    consumed by Compiled_Lattice_Cases.evaluate. Pass field_names explicitly
    only for focused tests or downstream solvers with a different field list.
    This function is intended to be called from a jax.jit closure over the
    static base VD, geometry and settings; SectionLayout leaves remain dynamic.
    """
    updated = inject_section_layouts_into_vortex_distribution(
        VD, geometry, section_layouts, settings
    )
    if field_names is None:
        try:
            from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM import (
                LATTICE_FIELDS,
            )
        except ImportError as exc:  # pragma: no cover - external submodule dependency
            raise ImportError("default field order requires the pinned RCAIDE_LEADS package") from exc
        field_names = LATTICE_FIELDS
    return tuple(updated[name] for name in field_names)
