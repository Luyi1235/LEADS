"""Smooth the exterior junction of the 737 tube and the growing wing body."""

import numpy as np
import pyvista as pv
from scipy.ndimage import map_coordinates


def _smoothstep(value):
    value = np.clip(value, 0, 1)
    return value**2 * (3 - 2 * value)


class WingBodyLoft:
    def __init__(self, wing_source, wing_target, fuselage, fuselage_rings):
        self.wing_source = wing_source
        self.wing_target = wing_target
        self.fuselage = fuselage
        self.body_rings = fuselage.source.reshape(len(fuselage_rings), -1, 3)
        self.curvature = np.array([segment.curvature for segment in fuselage_rings])
        source_nose = self.body_rings[0, 0, 0]
        forebody_length = wing_source[0, :, 0].mean() - source_nose
        forebody_position = (self.body_rings[:, 0, 0] - source_nose) / forebody_length
        self.nose_weight = 1 - _smoothstep(forebody_position)
        self.nose_anchors = (source_nose, wing_target[0, :, 0].min())

        # Register the centerbody ahead of the rest of the wing. Preserve
        # the layout at the tail roots, engine mounts, and outer wing.
        target_x = wing_target[:, :, 0]
        lead = target_x.min(axis=1, keepdims=True)
        chord = (target_x - lead) / (target_x.max(axis=1, keepdims=True) - lead)
        chord_weight = 1 - _smoothstep((chord - 0.10) / 0.60)
        span_weight = 1 - _smoothstep((wing_target[:, :1, 1] - 1.0) / 3.2)
        self.forebody_delta = (wing_target - wing_source) * (chord_weight * span_weight)[:, :, None]
        self.forebody_delta[:, :, 1] = 0

        # Concentrate the grid near the centerbody and near the local wing
        # camber plane. This resolves the rounded joint and the thin tips.
        self.full_grid = self._sample_grid(39, 29, 61, 33)
        self.drag_grid = self._sample_grid(24, 18, 35, 19)

    @staticmethod
    def _sample_grid(inner_count, outer_count, depth_count, camber_count):
        inner = np.linspace(0, 4.0, inner_count)
        outer = np.linspace(0, 1, outer_count)[1:]
        span_samples = np.r_[-(4 + outer[::-1]), -inner[:0:-1], inner, 4 + outer]
        z_offsets = np.unique(np.r_[
            np.linspace(-5.4, 5.4, depth_count),
            np.linspace(-0.27, 0.27, camber_count),
        ]).astype(np.float32)
        return span_samples, z_offsets

    def wing_at(self, fraction):
        wing = (1 - fraction) * self.wing_source + fraction * self.wing_target
        forebody_growth = _smoothstep((fraction - 0.20) / 0.62)
        wing += (1 - fraction) * forebody_growth * self.forebody_delta
        return wing

    def mesh_at(self, fraction, *, interactive=False):
        span_samples, z_offsets = self.drag_grid if interactive else self.full_grid
        wing = self.wing_at(fraction)
        span_end = wing[-2, 0, 1]
        outer = abs(span_samples) > 4
        y = span_samples.copy()
        y[outer] = np.sign(y[outer]) * (4 + (abs(y[outer]) - 4) * (span_end + 0.10 - 4))
        y[1], y[-2] = -span_end + 0.025, span_end - 0.025

        body = self.fuselage.points_at(fraction).reshape(self.body_rings.shape)
        # Once the forward wing section can carry the nose, move the cap
        # inside its skin so the contracting tube leaves no thin projection.
        anchor_nose = (1 - fraction) * self.nose_anchors[0] + fraction * self.nose_anchors[1]
        wing_nose = wing[0, :, 0].min()
        handoff = _smoothstep((fraction - 0.60) / 0.30)
        nose = (1 - handoff) * anchor_nose + handoff * (wing_nose + 0.40)
        body[:, :, 0] -= (body[0, 0, 0] - nose) * self.nose_weight[:, None]
        body_x = body[:, 0, 0]
        radius = 0.78 * (4 * fraction * (1 - fraction))
        # The rounded union can extend radius / 4 beyond either input.
        padding = 0.12 + radius / 4
        x_start = min(wing[:, :, 0].min(), body_x[0]) - padding
        x_end = max(wing[:, :, 0].max(), body_x[-1]) + padding
        x, lower, upper, chord_distance = self._wing_heights(wing[:-1], x_start, x_end, y, interactive)
        camber = (0.5 * (lower + upper)).astype(np.float32)
        half_thickness = (0.5 * (upper - lower)).astype(np.float32)
        offsets = z_offsets[None, None, :]
        wing_field = np.maximum(abs(offsets) - half_thickness[:, :, None], chord_distance[:, :, None])
        wing_field = np.maximum(wing_field, (abs(y) - span_end).astype(np.float32)[:, None, None])

        body_y, body_z = body[:, :, 1], body[:, :, 2]
        # Use the same minimum section radius in both the normalization and
        # its inverse. A zero radius would give the cap an unbounded plane.
        half_width = np.maximum(np.interp(x, body_x, np.ptp(body_y, axis=1) / 2), 1e-5)
        half_height = np.maximum(np.interp(x, body_x, np.ptp(body_z, axis=1) / 2), 1e-5)
        body_center_y = np.interp(x, body_x, (body_y.min(axis=1) + body_y.max(axis=1)) / 2)
        body_center_z = np.interp(x, body_x, (body_z.min(axis=1) + body_z.max(axis=1)) / 2)
        exponent = np.interp(x, body_x, self.curvature).astype(np.float32)
        z = camber[:, :, None] + offsets
        dz = abs(z - body_center_z.astype(np.float32)[:, :, None])
        dy = abs(y[:, None] - body_center_y)
        # The field evaluates the RCAIDE sections' superellipses in world
        # coordinates. Enforce the planes at the first and last stations.
        y_scaled = (dy / half_width).astype(np.float32)
        z_scaled = dz / half_height.astype(np.float32)[:, :, None]
        if np.all(exponent == 2):
            radial = np.sqrt(y_scaled[:, :, None] ** 2 + z_scaled**2)
        else:
            radial = y_scaled[:, :, None] ** exponent[:, :, None] + z_scaled ** exponent[:, :, None]
            radial **= 1 / exponent[:, :, None]
        section_radius = np.minimum(half_width, half_height).astype(np.float32)
        body_field = (radial - 1) * section_radius[:, :, None]
        body_field = np.maximum(body_field, np.maximum(body_x[0] - x, x - body_x[-1]).astype(np.float32)[:, :, None])

        # Apply a compact fillet only where the two surfaces approach each
        # other. Its radius tends to zero at both native reference layouts.
        rounded = np.maximum(radius - abs(wing_field - body_field), 0)
        field = np.minimum(wing_field, body_field) - rounded**2 / (4 * radius)
        grid = pv.ImageData(dimensions=(len(z_offsets), x.shape[1], len(y)))
        grid.point_data["surface"] = np.ascontiguousarray(field).ravel()
        # The grid includes the exact leading edge and camber plane. Offset
        # the contour slightly so it does not pass through those grid nodes.
        surface = grid.contour([-1e-5], scalars="surface", method="flying_edges")
        zi, xi, yi = np.array(surface.points).T
        z_value = map_coordinates(camber, [yi, xi], order=1) + np.interp(zi, np.arange(len(z_offsets)), z_offsets)
        surface.points = np.column_stack((
            map_coordinates(x, [yi, xi], order=1),
            np.interp(yi, np.arange(len(y)), y),
            z_value,
        ))
        surface.clear_data()
        # Remove extraction facets in physical space without a shrink pass.
        return surface.smooth_taubin(n_iter=12 if interactive else 28, pass_band=0.08, normalize_coordinates=True)

    @staticmethod
    def _wing_heights(sections, x_start, x_end, y, interactive):
        spans = sections[:, 0, 1]
        flat = sections.reshape(len(spans), -1)
        rings = np.column_stack([np.interp(abs(y), spans, values) for values in flat.T])
        rings = rings.reshape(len(y), *sections.shape[1:])
        # Follow the planform in the grid so the marching surface samples
        # the leading and trailing edge on every spanwise section.
        nose_x = rings[:, :, 0].min(axis=1)[:, None]
        trailing_x = rings[:, :, 0].max(axis=1)[:, None]
        ahead_count, chord_count, behind_count = (34, 65, 29) if interactive else (56, 105, 47)
        ahead = np.linspace(0, 1, ahead_count, endpoint=False)
        chord = 0.5 * (1 - np.cos(np.linspace(0, np.pi, chord_count)))
        behind = np.linspace(0, 1, behind_count)[1:]
        x = np.column_stack((
            x_start + ahead * (nose_x - x_start),
            nose_x + chord * (trailing_x - nose_x),
            trailing_x + behind * (x_end - trailing_x),
        ))
        lower = np.empty_like(x)
        upper = np.empty_like(lower)
        distance = np.empty_like(lower, dtype=np.float32)
        for index, ring in enumerate(rings):
            nose = np.argmin(ring[:, 0])
            heights = []
            for branch in (ring[:nose + 1], ring[nose:]):
                branch = branch[np.argsort(branch[:, 0])]
                heights.append(np.interp(x[index], branch[:, 0], branch[:, 2]))
            lower[index] = np.minimum(*heights)
            upper[index] = np.maximum(*heights)
            distance[index] = np.maximum(nose_x[index] - x[index], x[index] - trailing_x[index])
        return x, lower, upper, distance
