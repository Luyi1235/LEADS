from collections import defaultdict

import numpy as np
import pytest
from scipy.spatial import cKDTree

from tabs.visualize_geometry.aircraft_morph import collect_aircraft
from tabs.visualize_geometry.hwb_layout_path import build_hwb_layout_path, build_hwb_layout_vehicles
from tabs.visualize_geometry.visualize_geometry import VisualizeGeometryWidget


@pytest.fixture(scope="module")
def path():
    vehicles = build_hwb_layout_vehicles()
    draw = VisualizeGeometryWidget._draw_vehicle
    return vehicles, build_hwb_layout_path(draw, vehicles)


def test_native_anchors_and_finite_continuous_geometry(path):
    vehicles, tracks = path
    for index, fraction in enumerate((0, 0.5, 1)):
        selected = [track for track in tracks if track.scale_at(fraction) > 0]
        native_wings, native_groups = collect_aircraft(
            VisualizeGeometryWidget._draw_vehicle, vehicles[index], exterior_only=True,
        )
        for track, (native, _) in zip(selected[:2], native_wings, strict=True):
            # Extra span stations are interpolated without moving the
            # native stations at each anchor.
            distance, _ = cKDTree(track.points_at(fraction)).query(native.points)
            assert np.max(distance) < 1e-5
        for group in ("Wings", "Nacelles", "Booms", "Fuselages"):
            actual = [track.points_at(fraction) for track in selected[2:] if track.group == group]
            expected = [mesh.points for mesh, _ in native_groups[group]]
            assert len(actual) == len(expected)
            assert all(any(np.shape(points) == np.shape(native)
                           and np.allclose(points, native, atol=1e-6)
                           for native in expected) for points in actual)

    for fraction in np.linspace(0, 1, 101):
        engines = defaultdict(int)
        for track in tracks:
            if track.scale_at(fraction) > 0:
                if track.surface is None:
                    assert np.isfinite(track.points_at(fraction)).all()
                engines[track.group] += 1
        assert engines["Nacelles"] == engines["Propulsors"] == 2


def test_737_horizontal_tails_fold_into_hwb_fins(path):
    _, tracks = path
    folding = [track for track in tracks if track.leg == 0 and track.group == "Wings"
               and track.transform is not None and track.part.lifecycle == "matched"]
    native = [track for track in tracks if track.leg == 1 and track.group == "Wings"
              and np.shape(track.part.source) == (303, 3)]
    assert len(folding) == len(native) == 2
    for tail in folding:
        angles = []
        for fraction in (0, 0.15, 0.25, 0.35, 0.499):
            root, tip = tail.points_at(fraction).reshape(3, -1, 3)[[0, 1]].mean(axis=1)
            _, y, z = tip - root
            angles.append(np.degrees(np.arctan2(z, abs(y))))
            assert tail.scale_at(fraction) == 1
        assert angles[0] < 12
        assert 35 < angles[2] < 60
        assert angles[-1] > 65
        assert np.all(np.diff(angles) >= 0)
        target = min(native, key=lambda track: abs(track.mesh.center[1] - tail.part.target[:, 1].mean()))
        distance, _ = cKDTree(target.points_at(0.5)).query(tail.points_at(0.499))
        assert np.max(distance) < 0.005


@pytest.mark.parametrize("fraction", [0.05, 0.15, 0.25, 0.265, 0.325, 0.33, 0.35, 0.4, 0.45, 0.499])
def test_body_and_wing_form_one_closed_skin(path, fraction):
    _, tracks = path
    active = [track for track in tracks if track.scale_at(fraction) > 0]
    assert all(track.group != "Fuselages" for track in active)
    skin, = [track.mesh_at(fraction) for track in active if track.surface is not None]
    assert skin.n_cells > 0
    assert np.isfinite(skin.points).all()
    assert skin.n_open_edges == 0
    assert len(np.unique(skin.connectivity().cell_data["RegionId"])) == 1
    assert abs(skin.bounds.x_min) < 0.45
    if 0.325 <= fraction < 0.5:
        # A shrinking fuselage can reach the right x coordinate as a spike.
        # Check that the first section behind the nose has a usable width.
        section = skin.slice(normal="x", origin=(skin.bounds.x_min + 0.75, 0, 0))
        assert section.bounds.y_max - section.bounds.y_min > 0.9


@pytest.mark.parametrize("fraction", [0.15, 0.25, 0.35, 0.49, 0.65, 0.75])
def test_visible_tails_and_engine_mounts_have_body_contact(path, fraction):
    _, tracks = path
    groups = defaultdict(list)
    for track in tracks:
        if track.scale_at(fraction) > 0:
            if track.surface is not None:
                mesh = track.mesh_at(fraction)
            else:
                mesh = track.mesh.copy()
                mesh.points = track.points_at(fraction)
            groups[track.group].append(mesh.triangulate())

    def touches(part, supports):
        return any(part.collision(support, contact_mode=1)[1] for support in supports)

    main_surfaces = 1 if fraction < 0.5 else 2
    wings = groups["Wings"][:main_surfaces]
    fuselages = groups["Fuselages"]
    assert all(touches(body, wings) for body in fuselages)
    mounts = [boom for boom in groups["Booms"] if touches(boom, wings)]
    assert all(touches(tail, wings + fuselages + mounts) for tail in groups["Wings"][main_surfaces:])
    assert all(touches(nacelle, wings + mounts) for nacelle in groups["Nacelles"])
