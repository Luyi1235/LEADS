"""The exterior geometry path through the 737, HWB and BWB reference layouts."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from RCAIDE.Library.Plots.Geometry.plot_3d_rotor import generate_vtk_object

from .aircraft_morph import MorphPart, collect_aircraft
from .wing_body_loft import WingBodyLoft


PREVIEW_VERSION = 2
PREVIEW_PATH = "737-hwb-bwb"


def build_hwb_layout_vehicles(*, three_engine_bwb=False):
    """Create the three vehicle anchors for the GUI preview."""
    from VnV.Vehicles import Boeing_737, BWB
    from cross_layout_morphing.reference_cases.hybrid_wing_body import build_hybrid_wing_body

    bwb = BWB.vehicle_setup()
    if not three_engine_bwb:
        del bwb.networks.fuel.propulsors["center_propulsor"]
    return Boeing_737.vehicle_setup(), build_hybrid_wing_body(), bwb


def ease(value):
    return value * value * (3 - 2 * value)


def blend(source, target, fraction):
    return (1.0 - fraction) * source + fraction * target


@dataclass
class PathPart:
    """A component track defined on one of the two legs of the path."""

    leg: int
    part: MorphPart
    transform: object = None
    intermediate_only: bool = False
    anchor_only: bool = False
    surface: object = None
    retire_at: float | None = None
    component: str | None = None
    sections: object = None
    section_size: int | None = None

    @property
    def group(self):
        return self.part.group

    @property
    def mesh(self):
        return self.part.mesh

    @property
    def style(self):
        return self.part.style

    def scale_at(self, fraction):
        leg = int(fraction >= 0.5)
        if leg != self.leg or (self.intermediate_only and fraction in (0.0, 0.5, 1.0)):
            return 0.0
        if self.anchor_only and fraction not in (0.0, 0.5, 1.0):
            return 0.0
        local = ease(fraction * 2 - leg)
        if self.retire_at is not None and local >= self.retire_at:
            return 0.0
        return self.part.scale_at(local)

    def points_at(self, fraction, *, interactive=False):
        local = ease(fraction * 2 - self.leg)
        points = self.part.points_at(local)
        if self.transform is not None:
            return self.transform(points, local, interactive=interactive)
        return points

    def mesh_at(self, fraction, *, interactive=False):
        return self.surface(ease(fraction * 2 - self.leg), interactive=interactive)


def _main_wing_sections(wings, vehicles):
    spans = [
        [segment.percent_span_location for segment in vehicle.wings.main_wing.segments]
        for vehicle in vehicles
    ]
    stations = np.unique(np.concatenate(spans))
    result = []
    for halves, span in zip(wings, spans, strict=True):
        sides = []
        for mesh, style in halves:
            rings = mesh.points.reshape(len(span) + 1, -1, 3)
            values = rings[:-1].reshape(len(span), -1)
            points = np.column_stack([np.interp(stations, span, column) for column in values.T])
            points = points.reshape(len(stations), *rings.shape[1:])
            sides.append((np.concatenate([points, rings[-1:]]), style))
        result.append(sides)
    return result


def _part(group, record, source=None, target=None, **options):
    mesh, style = record
    points = np.array(mesh.points)
    return MorphPart(group, mesh, style, points if source is None else source,
                     points if target is None else target, **options)


def _same_mesh(source, target):
    if not np.array_equal(source[0].faces, target[0].faces) or source[0].n_points != target[0].n_points:
        raise ValueError("The reference component meshes have different connectivity.")
    return np.array(target[0].points)


def _wing_surface_at(wing, y, fraction):
    """Sample the corresponding upper and lower wing skin at a chord fraction."""
    sections = wing[:-1]
    positions = np.abs(sections[:, 0, 1])
    position = np.clip(abs(y), positions[0], positions[-1])
    index = np.clip(np.searchsorted(positions, position, side="right"), 1, len(positions) - 1)
    weight = (position - positions[index - 1]) / (positions[index] - positions[index - 1])
    ring = blend(sections[index - 1], sections[index], weight)
    x = blend(ring[:, 0].min(), ring[:, 0].max(), fraction)
    # Native airfoil rings run from one trailing edge to the nose and
    # back along the other skin. Twist can move the minimum-x point.
    nose = np.argmin(ring[:, 0])
    heights = []
    for branch in (ring[:nose + 1], ring[nose:]):
        branch = branch[np.argsort(branch[:, 0])]
        heights.append(np.interp(x, branch[:, 0], branch[:, 2]))
    return np.array([x, y, min(heights)]), np.array([x, y, max(heights)])


def _folding_tail(source, target, fairing, ring_size, fuselage, wing_source, wing_target, skin_at):
    """Register a 737 half tail to the corresponding HWB fin around its chord axis."""
    part = _part("Wings", source, target=_same_mesh(source, target))
    source_rings = part.source.reshape(-1, ring_size, 3)
    target_rings = part.target.reshape(-1, ring_size, 3)
    source_root = source_rings[0].mean(axis=0)
    target_root = target_rings[0].mean(axis=0)
    side = np.sign(target_root[1])

    def roll(points, angle):
        sine, cosine = np.sin(angle), np.cos(angle)
        x, y, z = points.T
        return np.column_stack((x, y * cosine - side * z * sine, side * y * sine + z * cosine))

    def cant(rings, root):
        _, y, z = rings[-2].mean(axis=0) - root
        return np.arctan2(z, side * y)

    start_angle = cant(source_rings, source_root)
    end_angle = cant(target_rings, target_root)
    start_shape = roll(part.source - source_root, -start_angle)
    # RCAIDE defines the positive airfoil ordinate on opposite sides of the
    # rotated chord for horizontal and vertical surfaces.
    end_shape = roll(target_rings[:, ::-1].reshape(-1, 3) - target_root, -end_angle)

    @lru_cache(maxsize=1)
    def hinge_at(fraction, interactive):
        if fraction == 0:
            return source_root
        if fraction == 1:
            return target_root
        shrink = ease(fraction)
        body_root = (blend(source_root, fuselage.target, shrink)
                     + (fraction - shrink) * fuselage.attachment_travel)
        y = target_root[1] * ease(np.clip((fraction - 0.12) / 0.88, 0, 1))
        wing = blend(wing_source, wing_target, fraction)
        lead, _ = _wing_surface_at(wing, y, 0)
        trail, _ = _wing_surface_at(wing, y, 1)
        dock = ease(np.clip((fraction - 0.15) / 0.41, 0, 1))
        wing_x = np.clip(blend(source_root[0], target_root[0], fraction),
                         lead[0] + 0.5, trail[0] - 2.0 * (1 - fraction))
        x = blend(body_root[0], wing_x, dock)

        skin = skin_at(fraction, interactive=interactive)
        hits, _ = skin.ray_trace((x, y, skin.bounds.z_max + 1), (x, y, skin.bounds.z_min - 1))
        if len(hits) >= 2:
            lowest, highest = hits[:, 2].min(), hits[:, 2].max()
            z = highest - min(0.18, (highest - lowest) / 2)
        else:
            # The corresponding wing section is the backup near a thin edge.
            chord = np.clip((x - lead[0]) / (trail[0] - lead[0]), 0, 1)
            lower, upper = _wing_surface_at(wing, y, chord)
            z = blend(lower[2], upper[2], 0.65)
        z = blend(body_root[2], z, ease(min(fraction / 0.15, 1)))
        z = blend(z, target_root[2], ease(np.clip((fraction - 0.88) / 0.12, 0, 1)))
        return np.array([x, y, z])

    def fold(_, fraction, *, interactive=False):
        angle = blend(start_angle, end_angle, ease(min(fraction / 0.85, 1)))
        return hinge_at(fraction, interactive) + roll(blend(start_shape, end_shape, fraction), angle)

    mount = _part("Booms", fairing, source=target_root, lifecycle="target")

    def move_mount(points, fraction, *, interactive=False):
        return points + hinge_at(fraction, interactive) - target_root

    return part, fold, mount, move_mount


def _engine_route(source, target, wing_a, wing_b):
    """Move an underwing pod around the trailing edge to its dorsal mount."""
    origin = np.array(source[0].center)
    destination = np.array(target[0].center)
    half_length = max((source[0].bounds.x_max - source[0].bounds.x_min) / 2,
                      (target[0].bounds.x_max - target[0].bounds.x_min) / 2)
    pod_radius = max(source[0].bounds.z_max - origin[2], destination[2] - target[0].bounds.z_min)

    def offset(fraction):
        center = blend(origin, destination, fraction)
        wing = blend(wing_a, wing_b, fraction)
        lower, upper = _wing_surface_at(wing, center[1], 0.88)
        _, trailing = _wing_surface_at(wing, center[1], 1.0)
        below = min(center[2], lower[2] - pod_radius - 0.18)
        above = max(center[2], upper[2] + pod_radius + 0.12)
        if fraction < 0.35:
            progress = ease(fraction / 0.35)
            desired_z = blend(origin[2], below, progress)
        elif fraction <= 0.65:
            progress = 1.0
            desired_z = blend(below, above, ease((fraction - 0.35) / 0.30))
        else:
            progress = ease((1.0 - fraction) / 0.35)
            desired_z = blend(center[2], above, progress)
        desired_x = blend(center[0], trailing[0] + half_length + 0.30, progress)
        return np.array([desired_x, center[1], desired_z]) - center

    return offset


def _mount_loft(wing_point, nacelle_point, radius):
    """Form a tapered solid between a wing skin and a nacelle."""
    axis = nacelle_point - wing_point
    axis /= max(np.linalg.norm(axis), 1e-9)
    side = np.cross(axis, [1.0, 0.0, 0.0])
    if np.linalg.norm(side) < 1e-8:
        side = np.cross(axis, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    chord = np.cross(side, axis)
    theta = np.linspace(0, 2 * np.pi, 21)
    profile = np.cos(theta)[:, None] * side * radius + np.sin(theta)[:, None] * chord * 3 * radius
    return np.array([
        blend(wing_point, nacelle_point, position) + scale * profile
        for position, scale in ((-0.12, 0.45), (0.1, 1.0), (0.85, 0.70), (1.05, 0.3))
    ])


def _connect_pod(style, wing_a, wing_b, pod_center):
    def points(fraction):
        center = pod_center(fraction)
        wing = blend(wing_a, wing_b, fraction)
        lead, _ = _wing_surface_at(wing, center[1], 0)
        trail, _ = _wing_surface_at(wing, center[1], 1)
        chord_fraction = np.clip((center[0] + 0.45 - lead[0]) / (trail[0] - lead[0]), 0.17, 0.88)
        lower, upper = _wing_surface_at(wing, center[1], chord_fraction)
        # Attach inside the local wing skin. The inboard attachment follows
        # the wing even while the nacelle goes around the trailing edge.
        attachment = blend(lower, upper, 0.50)
        radius = 0.17 * (np.sin(np.pi * fraction) ** 0.5)
        return _mount_loft(attachment, center, radius)

    record = (generate_vtk_object(points(0.5)), style)
    def mount_points(_, fraction, *, interactive=False):
        return points(fraction).reshape(-1, 3)

    return _part("Booms", record), mount_points


def build_hwb_layout_path(draw_vehicle, vehicles):
    """Build opaque, registered exterior meshes through the three native anchors."""
    whole = [collect_aircraft(draw_vehicle, vehicle, exterior_only=True) for vehicle in vehicles]
    wing_sets, groups = zip(*whole)
    wings = _main_wing_sections(wing_sets, vehicles)
    ring_size = wings[0][0][0].shape[1]
    tracks = []

    for leg in range(2):
        source, target = groups[leg:leg + 2]

        def add(part, transform=None, **options):
            tracks.append(PathPart(leg, part, transform, **options))

        halves = []
        for (a, style), (b, _) in zip(wings[leg], wings[leg + 1], strict=True):
            joined = MorphPart("Wings", generate_vtk_object(a), style, a.reshape(-1, 3), b.reshape(-1, 3))
            halves.append(joined)
            add(joined, anchor_only=(leg == 0), component="main_wing", section_size=ring_size)

        if leg == 0:
            root_a = halves[0].source[:ring_size].mean(axis=0)
            root_b = halves[0].target[:ring_size].mean(axis=0)
            fuselage, = source["Fuselages"]
            fuselage = _part("Fuselages", fuselage, target=root_b, lifecycle="source",
                             attachment_travel=root_b - root_a)
            add(fuselage, anchor_only=True)
            loft = WingBodyLoft(
                wings[0][0][0], wings[1][0][0], fuselage,
                list(vehicles[0].fuselages.fuselage.segments),
            )
            skin_at = lru_cache(maxsize=1)(loft.mesh_at)
            add(_part("Wings", (skin_at(0.5, interactive=False), fuselage.style)),
                intermediate_only=True, surface=skin_at, sections=loft.wing_at)

            # RCAIDE draws the horizontal stabilizer as two mirrored halves,
            # followed by the 737 center fin.
            horizontal = sorted(source["Wings"][:2], key=lambda record: -record[0].center[1])
            center_fin = _part("Wings", source["Wings"][2], target=root_b, lifecycle="source",
                               attachment_travel=root_b - root_a)
            retire_at = 0.72

            def lower_center_fin(points, fraction, *, interactive=False):
                if fraction == 0:
                    return points
                hinge = points[:ring_size].mean(axis=0)
                skin = skin_at(fraction, interactive=interactive)
                x, y = hinge[:2]
                hits, _ = skin.ray_trace((x, y, skin.bounds.z_max + 1), (x, y, skin.bounds.z_min - 1))
                buried = hinge.copy()
                if len(hits) >= 2:
                    buried[2] = min(buried[2], hits[:, 2].max() - 0.1)
                # Retract into the skin as the folding pair takes over.
                scale = 1 - ease(fraction / retire_at)
                return buried + scale * (points - hinge)

            add(center_fin, lower_center_fin, retire_at=retire_at, component="center_fin")

        for index, record in enumerate(target["Wings"]):
            side = int(record[0].center[1] < 0)
            if leg == 0:
                fin, fold, mount, move_mount = _folding_tail(
                    horizontal[side], record, target["Booms"][side], ring_size, fuselage,
                    wings[0][0][0], wings[1][0][0], skin_at,
                )
                add(fin, fold, component="tail")
                add(mount, move_mount)
            else:
                former = source["Wings"][index]
                add(_part("Wings", former, target=_same_mesh(former, record)), component="tail")
                fairing = source["Booms"][side]
                target_root = record[0].points[:ring_size].mean(axis=0)
                source_root = former[0].points[:ring_size].mean(axis=0)
                add(_part("Booms", fairing, target=target_root, lifecycle="source",
                          attachment_travel=target_root - source_root))

        for side in range(2):
            nacelle_a = source["Nacelles"][side]
            nacelle_b = target["Nacelles"][side]
            wing_a = wings[leg][side][0]
            wing_b = wings[leg + 1][side][0]
            route = (_engine_route(nacelle_a, nacelle_b, wing_a, wing_b) if leg == 1
                     else lambda fraction: np.zeros(3))

            def translate(points, fraction, *, interactive=False, route=route):
                return points + route(fraction)

            def center(fraction, a=np.array(nacelle_a[0].center), b=np.array(nacelle_b[0].center), route=route):
                return blend(a, b, fraction) + route(fraction)

            for group in ("Nacelles", "Propulsors"):
                a, b = source[group][side], target[group][side]
                add(_part(group, a, target=_same_mesh(a, b)), translate)
            mount, mount_points = _connect_pod(nacelle_a[1], wing_a, wing_b, center)
            tracks.append(PathPart(leg, mount, mount_points, intermediate_only=True))

            # Keep the native pylon fully present at the HWB anchor and move
            # it with its nacelle as the adjoining shape takes over.
            pylon = (target if leg == 0 else source)["Booms"][2 + side]
            if leg == 0:
                add(_part("Booms", pylon, source=np.array(nacelle_a[0].center), lifecycle="target",
                          attachment_travel=np.array(nacelle_b[0].center) - nacelle_a[0].center))
            else:
                add(_part("Booms", pylon, target=np.array(nacelle_b[0].center), lifecycle="source",
                          attachment_travel=np.array(nacelle_b[0].center) - nacelle_a[0].center), translate)

        if leg == 1 and len(target["Nacelles"]) == 3:
            wing_a = wings[1][0][0]
            wing_b = wings[2][0][0]
            _, point = _wing_surface_at(wing_a, 0, 0.91)
            _, anchor = _wing_surface_at(wing_b, 0, 0.91)
            for group in ("Nacelles", "Propulsors"):
                record = target[group][2]
                center_pod = _part(group, record, source=point, lifecycle="target", attachment_travel=anchor - point)
                add(center_pod)
                if group == "Nacelles":
                    mount, transform = _connect_pod(
                        record[1], wing_a, wing_b, lambda fraction, pod=center_pod: pod.points_at(fraction).mean(axis=0),
                    )
                    tracks.append(PathPart(leg, mount, transform, intermediate_only=True))

    return tracks
