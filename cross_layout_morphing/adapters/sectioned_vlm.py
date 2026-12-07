"""Build a fixed-topology RCAIDE VLM lattice from sectioned patch coordinates.

This adapter mirrors the panel/node bookkeeping consumed by the pinned
RCAIDE VLM solver. It is intentionally separate from RCAIDE's native
Vehicle-to-lattice generator so a JAX-morphed point array can supply the
coordinates while the discrete panel topology remains fixed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..geometry.aircraft import AircraftGeometry


RCAIDE_VLM_LATTICE_FIELDS = (
    "D", "SLOPE",
    "XA1", "XA2", "XAH", "XA_TE",
    "XB1", "XB2", "XBH", "XB_TE",
    "XC", "XCH", "Y",
    "YA1", "YA2", "YAC", "YAH", "YA_TE",
    "YB1", "YB2", "YBC", "YBH", "YB_TE",
    "YC", "YCH", "Z",
    "ZA1", "ZA2", "ZAC", "ZAH", "ZA_TE",
    "ZB1", "ZB2", "ZBC", "ZBH", "ZB_TE",
    "ZC", "ZCH", "chord_lengths", "normals",
    "tangent_incidence_angle", "wing_areas",
)


class VLMDistribution(dict):
    """Dictionary with attribute access, compatible with RCAIDE's Data usage."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


def _flatten(values: Any, xp: Any) -> Any:
    return xp.reshape(values, (-1,))


def _case_batch(values: Any, n_cases: int, xp: Any) -> Any:
    array = xp.asarray(values)
    return xp.tile(
        array[None, ...],
        (n_cases,) + (1,) * array.ndim,
    )


def _case_batch_static(values: Any, n_cases: int) -> np.ndarray:
    array = np.asarray(values)
    return np.tile(
        array[None, ...],
        (n_cases,) + (1,) * array.ndim,
    )


def sectioned_aircraft_to_vlm_distribution(
    aircraft: AircraftGeometry,
    point_arrays: Mapping[str, Any] | None = None,
    *,
    n_cases: int = 1,
    xp: Any | None = None,
    vortex_lift: bool | Mapping[str, bool] | None = None,
    patch_order: Sequence[str] | None = None,
) -> VLMDistribution:
    """Build RCAIDE-style panel fields from a multi-patch camber-line lattice.

    Each SectionedSurface is treated as one explicit VLM lifting surface.
    Its point array must be ordered root-to-tip in the span direction and
    leading-edge-to-trailing-edge along the section curve. Both sides of a
    symmetric aircraft should be supplied as separate patches; this function
    does not add mirrored surfaces implicitly.

    Parameters
    ----------
    aircraft:
        Static patch IDs, roles, and surface parameter-grid metadata.
    point_arrays:
        Optional dynamic point arrays, such as the output of
        morph_aircraft_points. When omitted, the stored endpoint coordinates
        are used.
    n_cases:
        Number of flow cases. The generated coordinate fields are repeated
        along the leading case dimension expected by RCAIDE's VLM solver.
    xp:
        NumPy by default; pass jax.numpy to keep a morphed lattice differentiable.
    vortex_lift:
        Optional override: one boolean for all patches or a mapping from patch
        ID to flag. If omitted, each SurfacePatch.vortex_lift value is used.
    patch_order:
        Optional explicit panel assembly order. This is useful when comparing
        against native RCAIDE output, whose order follows the vehicle's wing
        and fuselage component collections rather than sorted patch IDs.

    Notes
    -----
    The returned distribution contains the lattice fields consumed by the
    pinned RCAIDE VLM implementation plus its strip/panel topology metadata.
    The caller still supplies a native RCAIDE geometry object containing
    reference area/chord/span, center of gravity, and network metadata to VLM.
    Native solver parity for arbitrary morphed patches remains an integration
    validation task.
    """
    if not isinstance(aircraft, AircraftGeometry):
        raise TypeError("aircraft must be an AircraftGeometry.")
    if isinstance(n_cases, bool) or int(n_cases) != n_cases or n_cases < 1:
        raise ValueError("n_cases must be a positive integer.")
    n_cases = int(n_cases)
    if xp is None:
        xp = np

    if patch_order is None:
        patch_ids = aircraft.patch_ids
    else:
        if isinstance(patch_order, (str, bytes)) or not isinstance(patch_order, Sequence):
            raise TypeError("patch_order must be a sequence of patch IDs or None.")
        patch_ids = tuple(patch_order)
        if (
            len(patch_ids) != len(aircraft.patch_ids)
            or len(set(patch_ids)) != len(patch_ids)
            or set(patch_ids) != set(aircraft.patch_ids)
        ):
            raise ValueError("patch_order must contain every patch ID exactly once.")
    if point_arrays is None:
        point_arrays = {
            patch_id: aircraft.patches[patch_id].surface.points
            for patch_id in patch_ids
        }
    if not isinstance(point_arrays, Mapping) or set(point_arrays) != set(patch_ids):
        raise ValueError(
            "point_arrays must contain exactly one array for every aircraft patch."
        )
    if vortex_lift is None:
        vortex_lift_flags = [
            bool(aircraft.patches[patch_id].vortex_lift)
            for patch_id in patch_ids
        ]
    elif isinstance(vortex_lift, Mapping):
        unknown = set(vortex_lift) - set(patch_ids)
        if unknown:
            raise ValueError(f"vortex_lift contains unknown patch IDs: {sorted(unknown)}")
        vortex_lift_flags = [bool(vortex_lift.get(patch_id, False)) for patch_id in patch_ids]
    elif isinstance(vortex_lift, (bool, np.bool_)):
        vortex_lift_flags = [bool(vortex_lift)] * len(patch_ids)
    else:
        raise TypeError("vortex_lift must be None, a boolean, or a patch-ID mapping.")

    component_order = tuple(dict.fromkeys(
        aircraft.patches[patch_id].component_id or patch_id
        for patch_id in patch_ids
    ))
    component_index = {
        component_id: index + 1
        for index, component_id in enumerate(component_order)
    }
    component_metadata: dict[str, tuple[bool, bool]] = {}
    for patch_id in patch_ids:
        patch = aircraft.patches[patch_id]
        component_id = patch.component_id or patch_id
        metadata = (
            bool(patch.symmetric or patch.role == "fuselage_vlm_surface"),
            patch.role in ("vertical_tail", "vertical_wing"),
        )
        if component_id in component_metadata and component_metadata[component_id] != metadata:
            raise ValueError(
                f"Patches belonging to component {component_id!r} have inconsistent "
                "symmetry or vertical-surface metadata."
            )
        component_metadata[component_id] = metadata

    coordinate_fields = (
        "X", "Y", "Z",
        "XA1", "YA1", "ZA1", "XA2", "YA2", "ZA2",
        "XB1", "YB1", "ZB1", "XB2", "YB2", "ZB2",
        "XAH", "YAH", "ZAH", "XBH", "YBH", "ZBH",
        "XCH", "YCH", "ZCH",
        "XAC", "YAC", "ZAC", "XBC", "YBC", "ZBC",
        "XC", "YC", "ZC",
        "CS", "DY",
    )
    coordinate_parts: dict[str, list[Any]] = {
        field: [] for field in coordinate_fields
    }

    n_sw_values: list[int] = []
    n_cw_values: list[int] = []
    horizontal_tail_values: list[int] = []
    vertical_wing_values: list[int] = []
    symmetric_wing_values: list[int] = []
    wing_area_values: list[Any] = []
    panels_per_strip_parts: list[np.ndarray] = []
    chordwise_panel_number_parts: list[np.ndarray] = []
    leading_edge_parts: list[np.ndarray] = []
    trailing_edge_parts: list[np.ndarray] = []
    exposed_leading_edge_parts: list[np.ndarray] = []
    chordwise_breaks_parts: list[np.ndarray] = []
    spanwise_breaks_values: list[int] = []
    surface_id_parts: list[np.ndarray] = []
    surface_id_full_parts: list[np.ndarray] = []

    panel_offset = 0
    strip_offset = 0
    for patch_index, patch_id in enumerate(patch_ids):
        patch = aircraft.patches[patch_id]
        if patch.role == "fuselage":
            raise NotImplementedError(
                "Full fuselage VLM panel generation is not supported by this camber-patch adapter."
            )
        points = xp.asarray(point_arrays[patch_id])
        expected_shape = patch.surface.points.shape
        if points.shape != expected_shape:
            raise ValueError(
                f"Point array for patch {patch_id!r} must have shape "
                f"{expected_shape}; received {points.shape}."
            )
        if points.ndim != 3 or points.shape[0] < 2 or points.shape[1] < 2 or points.shape[2] != 3:
            raise ValueError(
                f"Patch {patch_id!r} must have at least a 2x2 grid of 3D points."
            )
        if xp is np and not np.all(np.isfinite(points)):
            raise ValueError(f"Point array for patch {patch_id!r} must be finite.")

        n_span, n_curve = points.shape[:2]
        n_spanwise = n_span - 1
        n_chordwise = n_curve - 1
        n_panels = n_spanwise * n_chordwise
        n_nodes = n_span * n_curve
        surface_id = patch_index + 1

        leading = np.zeros(n_panels, dtype=bool)
        trailing = np.zeros(n_panels, dtype=bool)
        leading[::n_chordwise] = True
        trailing[n_chordwise - 1::n_chordwise] = True

        panels_per_strip = np.full(n_panels, n_chordwise, dtype=np.int16)
        chordwise_numbers = np.tile(
            np.arange(1, n_chordwise + 1, dtype=np.int16),
            n_spanwise,
        )
        chordwise_breaks = panel_offset + np.arange(
            n_panels, dtype=np.int32
        )[::n_chordwise]

        panels_per_strip_parts.append(panels_per_strip)
        chordwise_panel_number_parts.append(chordwise_numbers)
        leading_edge_parts.append(leading)
        trailing_edge_parts.append(trailing)
        exposed_leading_edge_parts.append(np.ones(n_spanwise, dtype=np.int8))
        chordwise_breaks_parts.append(chordwise_breaks)
        spanwise_breaks_values.append(strip_offset)
        component_id = patch.component_id or patch_id
        side_sign = -1 if patch.side == "negative" else 1
        native_surface_id = component_index[component_id] * side_sign
        surface_id_parts.append(np.full(n_panels, native_surface_id, dtype=np.int32))
        surface_id_full_parts.append(
            np.full(n_nodes, native_surface_id, dtype=np.int32)
        )

        n_sw_values.append(n_spanwise)
        n_cw_values.append(n_chordwise)
        horizontal_tail_values.append(int(patch.role == "horizontal_tail"))
        delta_curve = points[:, 1:, :] - points[:, :-1, :]
        quarter_chord = points[:, :-1, :] + 0.25 * delta_curve
        three_quarter_chord = points[:, :-1, :] + 0.75 * delta_curve

        panel_corners = {
            "XA1": points[:-1, :-1, 0],
            "YA1": points[:-1, :-1, 1],
            "ZA1": points[:-1, :-1, 2],
            "XA2": points[:-1, 1:, 0],
            "YA2": points[:-1, 1:, 1],
            "ZA2": points[:-1, 1:, 2],
            "XB1": points[1:, :-1, 0],
            "YB1": points[1:, :-1, 1],
            "ZB1": points[1:, :-1, 2],
            "XB2": points[1:, 1:, 0],
            "YB2": points[1:, 1:, 1],
            "ZB2": points[1:, 1:, 2],
            "XAH": quarter_chord[:-1, :, 0],
            "YAH": quarter_chord[:-1, :, 1],
            "ZAH": quarter_chord[:-1, :, 2],
            "XBH": quarter_chord[1:, :, 0],
            "YBH": quarter_chord[1:, :, 1],
            "ZBH": quarter_chord[1:, :, 2],
            "XCH": 0.5 * (quarter_chord[:-1, :, 0] + quarter_chord[1:, :, 0]),
            "YCH": 0.5 * (quarter_chord[:-1, :, 1] + quarter_chord[1:, :, 1]),
            "ZCH": 0.5 * (quarter_chord[:-1, :, 2] + quarter_chord[1:, :, 2]),
            "XAC": three_quarter_chord[:-1, :, 0],
            "YAC": three_quarter_chord[:-1, :, 1],
            "ZAC": three_quarter_chord[:-1, :, 2],
            "XBC": three_quarter_chord[1:, :, 0],
            "YBC": three_quarter_chord[1:, :, 1],
            "ZBC": three_quarter_chord[1:, :, 2],
            "XC": 0.5 * (three_quarter_chord[:-1, :, 0] + three_quarter_chord[1:, :, 0]),
            "YC": 0.5 * (three_quarter_chord[:-1, :, 1] + three_quarter_chord[1:, :, 1]),
            "ZC": 0.5 * (three_quarter_chord[:-1, :, 2] + three_quarter_chord[1:, :, 2]),
        }
        for field, values in panel_corners.items():
            coordinate_parts[field].append(_flatten(values, xp))

        for axis, field in enumerate(("X", "Y", "Z")):
            coordinate_parts[field].append(_flatten(points[:, :, axis], xp))

        station_chord = xp.sqrt(
            (points[:, -1, 0] - points[:, 0, 0]) ** 2
            + (points[:, -1, 2] - points[:, 0, 2]) ** 2
        )
        strip_chord = 0.5 * (station_chord[:-1] + station_chord[1:])
        span_axis = 2 if patch.role in ("vertical_tail", "vertical_wing") else 1
        delta_span = xp.abs(
            points[1:, 0, span_axis] - points[:-1, 0, span_axis]
        )
        wing_area_values.append(xp.sum(strip_chord * delta_span))
        coordinate_parts["CS"].append(strip_chord)
        coordinate_parts["DY"].append(delta_span)

        panel_offset += n_panels
        strip_offset += n_spanwise

    raw = {
        field: xp.concatenate(parts, axis=0)
        for field, parts in coordinate_parts.items()
    }
    panels_per_strip = np.concatenate(panels_per_strip_parts)
    leading_edge = np.concatenate(leading_edge_parts)
    trailing_edge = np.concatenate(trailing_edge_parts)
    leading_indices = np.flatnonzero(leading_edge)
    trailing_indices = np.flatnonzero(trailing_edge)
    strip_of_panel = np.repeat(
        np.arange(leading_indices.size),
        panels_per_strip[leading_indices],
    )
    trailing_edge_of_panel = trailing_indices[strip_of_panel]

    x1c = 0.5 * (raw["XA1"] + raw["XB1"])
    x2c = 0.5 * (raw["XA2"] + raw["XB2"])
    z1c = 0.5 * (raw["ZA1"] + raw["ZB1"])
    z2c = 0.5 * (raw["ZA2"] + raw["ZB2"])
    slope_numerator = z2c - z1c
    slope_denominator = x2c - x1c
    if xp is np and np.any(
        np.hypot(slope_denominator, slope_numerator) <= np.finfo(float).tiny
    ):
        raise ValueError("The VLM lattice contains a degenerate panel.")
    safe_slope_denominator = xp.where(
        xp.abs(slope_denominator) > np.finfo(float).eps,
        slope_denominator,
        xp.where(slope_numerator >= 0.0, np.finfo(float).eps, -np.finfo(float).eps),
    )
    slope = slope_numerator / safe_slope_denominator

    bound_span = xp.sqrt(
        (raw["YAH"] - raw["YBH"]) ** 2
        + (raw["ZAH"] - raw["ZBH"]) ** 2
    )
    D = bound_span[leading_indices]

    sweep_angle = xp.arctan2(
        raw["XA1"] - raw["XB1"],
        raw["YA1"] - raw["YB1"],
    )
    panel_sweeps = xp.where(
        sweep_angle > 0.5 * np.pi,
        sweep_angle - np.pi,
        xp.where(sweep_angle < -0.5 * np.pi, sweep_angle + np.pi, sweep_angle),
    )
    panel_sweeps = xp.where(
        raw["YA1"] > raw["YB1"], -panel_sweeps, panel_sweeps
    )
    leading_edge_sweeps = panel_sweeps[leading_indices]
    chord_widths = xp.abs(
        raw["YB1"] - raw["YA1"]
    )[leading_indices]

    leading_x = x1c[leading_indices]
    leading_z = z1c[leading_indices]
    trailing_x = x2c[trailing_indices]
    trailing_z = z2c[trailing_indices]
    strip_chords = xp.sqrt(
        (trailing_x - leading_x) ** 2
        + (trailing_z - leading_z) ** 2
    )
    tangent_numerator = leading_z - trailing_z
    tangent_denominator = leading_x - trailing_x
    if xp is np and np.any(
        np.hypot(tangent_denominator, tangent_numerator) <= np.finfo(float).tiny
    ):
        raise ValueError("The VLM lattice contains a degenerate chordwise strip.")
    safe_tangent_denominator = xp.where(
        xp.abs(tangent_denominator) > np.finfo(float).eps,
        tangent_denominator,
        xp.where(
            tangent_numerator >= 0.0,
            np.finfo(float).eps,
            -np.finfo(float).eps,
        ),
    )
    tangent_incidence = (
        tangent_numerator / safe_tangent_denominator
    )[strip_of_panel]
    chord_lengths = strip_chords[strip_of_panel]

    panel_p1p2 = xp.stack(
        (
            raw["XB1"] - raw["XA1"],
            raw["YB1"] - raw["YA1"],
            raw["ZB1"] - raw["ZA1"],
        ),
        axis=-1,
    )
    panel_p1p3 = xp.stack(
        (
            raw["XA2"] - raw["XA1"],
            raw["YA2"] - raw["YA1"],
            raw["ZA2"] - raw["ZA1"],
        ),
        axis=-1,
    )
    cross = xp.cross(panel_p1p2, panel_p1p3)
    normal_magnitude = xp.linalg.norm(cross, axis=1)
    if xp is np and np.any(normal_magnitude <= 0.0):
        raise ValueError("The VLM lattice contains a degenerate panel.")
    safe_normal_magnitude = xp.where(
        normal_magnitude > 0.0, normal_magnitude, 1.0
    )
    unit_normals = cross / safe_normal_magnitude[:, None]
    reversed_strip = raw["YAH"] > raw["YBH"]
    side = xp.where(reversed_strip, -1.0, 1.0)
    flip = (
        unit_normals[:, 2] * side * (raw["YBC"] - raw["YAC"])
        - unit_normals[:, 1] * side * (raw["ZBC"] - raw["ZAC"])
    ) < 0.0
    normals = xp.where(flip[:, None], -unit_normals, unit_normals)

    raw_derived = {
        "D": D,
        "SLOPE": slope,
        "leading_edge_sweeps": leading_edge_sweeps,
        "chord_widths": chord_widths,
        "tangent_incidence_angle": tangent_incidence,
        "chord_lengths": chord_lengths,
        "strip_chord_lengths": strip_chords,
        "normals": normals,
        "wing_areas": xp.stack(wing_area_values),
        "XA_TE": raw["XA2"][trailing_edge_of_panel],
        "YA_TE": raw["YA2"][trailing_edge_of_panel],
        "ZA_TE": raw["ZA2"][trailing_edge_of_panel],
        "XB_TE": raw["XB2"][trailing_edge_of_panel],
        "YB_TE": raw["YB2"][trailing_edge_of_panel],
        "ZB_TE": raw["ZB2"][trailing_edge_of_panel],
        "Y_SW": raw["YC"][trailing_indices],
    }

    static_arrays = {
        "n_sw": np.asarray(n_sw_values, dtype=np.int16),
        "n_cw": np.asarray(n_cw_values, dtype=np.int16),
        "horizontal_tail": np.asarray(horizontal_tail_values, dtype=np.int8),
        "vertical_wing": np.asarray(
            [int(component_metadata[key][1]) for key in component_order],
            dtype=np.int8,
        ),
        "symmetric_wings": np.asarray(
            [int(component_metadata[key][0]) for key in component_order],
            dtype=np.int8,
        ),
        "vortex_lift": np.asarray(vortex_lift_flags, dtype=bool),
        "panels_per_strip": panels_per_strip,
        "chordwise_panel_number": np.concatenate(chordwise_panel_number_parts),
        "leading_edge_indices": leading_edge,
        "trailing_edge_indices": trailing_edge,
        "exposed_leading_edge_flag": np.concatenate(exposed_leading_edge_parts),
        "chordwise_breaks": np.concatenate(chordwise_breaks_parts),
        "spanwise_breaks": np.asarray(spanwise_breaks_values, dtype=np.int32),
        "surface_ID": np.concatenate(surface_id_parts),
        "surface_ID_full": np.concatenate(surface_id_full_parts),
    }

    distribution = VLMDistribution()
    for field, values in raw.items():
        distribution[field] = _case_batch(values, n_cases, xp)
    for field, values in raw_derived.items():
        distribution[field] = _case_batch(values, n_cases, xp)
    for field, values in static_arrays.items():
        distribution[field] = _case_batch_static(values, n_cases)

    distribution["n_cp"] = int(panel_offset)
    distribution["n_w"] = len(patch_ids)
    distribution["n_f"] = sum(
        aircraft.patches[patch_id].role == "fuselage_vlm_surface"
        for patch_id in patch_ids
    )
    distribution["counter"] = len(component_order)
    return distribution
