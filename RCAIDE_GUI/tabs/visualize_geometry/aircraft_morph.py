"""Display interpolation between the native 737 and BWB component meshes."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pyvista as pv

from RCAIDE.Library.Plots.Geometry.plot_3d_rotor import generate_vtk_object


PART_GROUPS = {
    "Fuselages": "fuselage_actors",
    "Wings": "wing_actors",
    "Nacelles": "nacelle_actors",
    "Propulsors": "propulsor_actors",
    "Booms": "boom_actors",
    "Fuel Tanks": "fuel_tank_actors",
    "Cargo Bays": "cargo_bay_actors",
    "Landing Gear": "landing_gear_actors",
    "Cabins": "cabin_actors",
    "Systems": "system_actors",
}


class MeshCollector:
    """Record the meshes and styling produced by the normal vehicle drawer."""

    def __init__(self):
        self.meshes = {}

    def add_mesh(self, mesh, *, color, opacity, **kwargs):
        actor = pv.Actor()
        actor.GetProperty().SetColor(color)
        actor.GetProperty().SetOpacity(opacity)
        self.meshes[id(actor)] = (mesh, actor)
        return actor


def collect_aircraft(draw_vehicle, vehicle, *, exterior_only=False):
    collector = MeshCollector()
    drawing = SimpleNamespace(
        plotter=collector, _show_lopa=not exterior_only, _show_fuel_tanks=not exterior_only,
        _show_cargo_bays=not exterior_only,
        **{attr: [] for attr in PART_GROUPS.values()},
    )
    main_wing = []
    draw_vehicle(drawing, vehicle, main_wing_actors=main_wing)
    groups = {}
    for name, attr in PART_GROUPS.items():
        groups[name] = [
            collector.meshes.pop(id(actor))
            for actor in getattr(drawing, attr)
            if actor not in main_wing
        ]
    # The native LOPA helper emits separate mesh batches for the seats.
    groups["Cabins"].extend(
        record for key, record in collector.meshes.items()
        if all(key != id(actor) for actor in main_wing)
    )
    return [collector.meshes[id(actor)] for actor in main_wing], groups


def _common_wing_sections(source, target, source_wing, target_wing):
    source_span = np.array([s.percent_span_location for s in source_wing.segments])
    target_span = np.array([s.percent_span_location for s in target_wing.segments])
    sections = np.union1d(source_span, target_span)

    def resample(mesh, span):
        # The native wing generator appends a tip cap after the last airfoil.
        rings = np.asarray(mesh.points).reshape(len(span) + 1, -1, 3)
        flat = rings[:-1].reshape(len(span), -1)
        interpolated = np.column_stack([
            np.interp(sections, span, column) for column in flat.T
        ])
        return np.concatenate((interpolated.reshape(-1, *rings.shape[1:]), rings[-1:]))

    return resample(source, source_span), resample(target, target_span)


@dataclass
class MorphPart:
    group: str
    mesh: pv.PolyData
    style: pv.Actor
    source: np.ndarray
    target: np.ndarray
    lifecycle: str = "matched"
    attachment_travel: np.ndarray | None = None

    def scale_at(self, alpha):
        growth = alpha * alpha * (3 - 2 * alpha)
        if self.lifecycle == "source":
            return 1 - growth
        if self.lifecycle == "target":
            return growth
        return 1.0

    def points_at(self, alpha):
        blend = alpha
        if self.lifecycle == "source":
            blend = 1 - self.scale_at(alpha)
        elif self.lifecycle == "target":
            blend = self.scale_at(alpha)
        points = self.source + blend * (self.target - self.source)
        if self.attachment_travel is not None:
            points += (alpha - blend) * self.attachment_travel
        return points


def _wing_attachment(part, target_center):
    """Map a point between the target wing skins to the registered source wing."""
    wing = part.mesh.triangulate()
    wing.points = part.target.copy()
    x, y, _ = target_center
    hits, cells = wing.ray_trace(
        (x, y, wing.bounds.z_min - 1), (x, y, wing.bounds.z_max + 1)
    )
    if len(hits) < 2:
        raise ValueError(f"BWB stabilizer root at ({x:.2f}, {y:.2f}) misses the wing skins.")

    source_hits = []
    for index in (0, -1):
        ids = wing.get_cell(int(cells[index])).point_ids
        vertices = part.target[ids]
        basis = (vertices[1:] - vertices[0]).T
        weights = np.linalg.lstsq(basis, hits[index] - vertices[0], rcond=None)[0]
        source_vertices = part.source[ids]
        source_hits.append(source_vertices[0] + weights @ (source_vertices[1:] - source_vertices[0]))
    return np.mean(source_hits, axis=0), (hits[0] + hits[-1]) / 2


def build_aircraft_morph(draw_vehicle, source, target, *, legacy_fade=False):
    source_wings, source_groups = collect_aircraft(draw_vehicle, source)
    target_wings, target_groups = collect_aircraft(draw_vehicle, target)
    if len(source_wings) != 2 or len(target_wings) != 2:
        raise ValueError("The 737 and BWB references must each have two main-wing halves.")
    parts = []
    for (source_mesh, style), (target_mesh, _) in zip(source_wings, target_wings):
        a, b = _common_wing_sections(
            source_mesh, target_mesh, source.wings["main_wing"], target.wings["main_wing"]
        )
        parts.append(MorphPart("Wings", generate_vtk_object(a), style, a.reshape(-1, 3), b.reshape(-1, 3)))

    source_surface = np.concatenate([part.source for part in parts])
    target_surface = np.concatenate([part.target for part in parts])
    # At the 737 centerline this station lies inside the fuselage and the
    # main-wing root. The fuselage and its tails share one affine transform.
    ring_size = source_wings[0][0].n_points // (len(source.wings["main_wing"].segments) + 1)
    body_at_737 = parts[0].source[:ring_size].mean(axis=0)
    body_at_bwb = parts[0].target[:ring_size].mean(axis=0)
    body_travel = body_at_bwb - body_at_737
    main_wings = tuple(parts)

    def attachment(center, current_surface, other_surface):
        # Keep disappearing or appearing pieces close to the moving airframe.
        index = np.argmin(np.linalg.norm(current_surface - center, axis=1))
        return other_surface[index]

    for group in PART_GROUPS:
        old_parts = source_groups[group]
        new_parts = list(target_groups[group])
        for mesh, style in old_parts:
            # Match same-side propulsion and wheel meshes with the same connectivity.
            matches = [
                index for index, (candidate, _) in enumerate(new_parts)
                if group in {"Nacelles", "Propulsors", "Landing Gear"}
                and mesh.n_points == candidate.n_points
                and np.array_equal(mesh.faces, candidate.faces)
                and np.sign(round(mesh.center[1], 2)) == np.sign(round(candidate.center[1], 2))
            ]
            if matches:
                target_index = min(
                    matches,
                    key=lambda index: np.linalg.norm(
                        np.asarray(new_parts[index][0].center) - mesh.center
                    ),
                )
                target_mesh, _ = new_parts.pop(target_index)
                parts.append(MorphPart(group, mesh, style, np.array(mesh.points), np.array(target_mesh.points)))
            else:
                if not legacy_fade and group in {"Fuselages", "Wings", "Cabins", "Cargo Bays"}:
                    parts.append(MorphPart(
                        group, mesh, style, np.array(mesh.points), body_at_bwb,
                        "source", body_travel,
                    ))
                else:
                    point = attachment(mesh.center, source_surface, target_surface)
                    parts.append(MorphPart(group, mesh, style, np.array(mesh.points), point, "source"))
        for mesh, style in new_parts:
            if not legacy_fade and group == "Wings":
                root = mesh.points[:ring_size].mean(axis=0)
                wing = min(main_wings, key=lambda part: abs(root[1] - part.target[:, 1].mean()))
                source_anchor, target_anchor = _wing_attachment(wing, root)
                parts.append(MorphPart(
                    group, mesh, style, source_anchor, np.array(mesh.points),
                    "target", target_anchor - source_anchor,
                ))
            else:
                point = attachment(mesh.center, target_surface, source_surface)
                parts.append(MorphPart(group, mesh, style, point, np.array(mesh.points), "target"))
    return parts
