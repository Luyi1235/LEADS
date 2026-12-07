from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest

import cross_layout_morphing.adapters.rcaide_vlm as rcaide_vlm
from cross_layout_morphing.adapters.rcaide_vlm import (
    _spanwise_station_coordinates,
    rcaide_wing_to_sectioned_surface,
)


def make_wing(*, vertical=False, xz_symmetric=True):
    root = SimpleNamespace(
        percent_span_location=0.0,
        root_chord_percent=1.0,
        twist=0.0,
        dihedral_outboard=0.0,
        origin=np.array([[0.0, 0.0, 0.0]]),
        sweeps=SimpleNamespace(leading_edge=0.0),
    )
    tip = SimpleNamespace(
        percent_span_location=1.0,
        root_chord_percent=0.5,
        twist=0.0,
        dihedral_outboard=0.0,
        origin=np.array([[0.0, 0.0, 0.0]]),
        sweeps=SimpleNamespace(leading_edge=0.0),
    )
    return SimpleNamespace(
        tag="test_wing",
        spans=SimpleNamespace(projected=10.0),
        chords=SimpleNamespace(root=4.0),
        origin=np.array([[1.0, 2.0, 3.0]]),
        xz_plane_symmetric=xz_symmetric,
        yz_plane_symmetric=False,
        xy_plane_symmetric=False,
        vertical=vertical,
        segments=OrderedDict((("root", root), ("tip", tip))),
        control_surfaces={},
    )


def make_layout(n_stations=3):
    station = SimpleNamespace(
        segment=0,
        airfoil_x=np.array([0.0, 0.5, 1.0]),
        airfoil_z=np.array([0.0, 0.1, 0.0]),
    )
    return SimpleNamespace(stations=[station for _ in range(n_stations)])


def test_spanwise_station_coordinates_match_vlm_conventions():
    uniform = _spanwise_station_coordinates(5.0, 2, False)
    cosine = _spanwise_station_coordinates(5.0, 2, True)
    np.testing.assert_allclose(uniform, [0.0, 2.5, 5.0])
    np.testing.assert_allclose(cosine[[0, -1]], [0.0, 5.0], atol=1.0e-14)
    assert np.all(np.diff(cosine) > 0.0)


def test_imported_positive_and_negative_wing_patches_follow_native_origin_mirroring():
    wing = make_wing()
    layout = make_layout()

    positive = rcaide_wing_to_sectioned_surface(
        wing, 2, 2, cosine_spacing=False, side="positive", layout=layout
    )
    negative = rcaide_wing_to_sectioned_surface(
        wing, 2, 2, cosine_spacing=False, side="negative", layout=layout
    )

    assert positive.points.shape == (3, 3, 3)
    np.testing.assert_allclose(positive.span_eta, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(positive.points[:, :, 0], negative.points[:, :, 0])
    np.testing.assert_allclose(positive.points[:, :, 2], negative.points[:, :, 2])
    # RCAIDE mirrors the local span coordinate and component origin together.
    np.testing.assert_allclose(
        positive.points[:, :, 1] + negative.points[:, :, 1],
        0.0,
    )


def test_imported_wing_coordinates_match_chord_and_taper_scaling():
    wing = make_wing()
    surface = rcaide_wing_to_sectioned_surface(
        wing, 2, 2, cosine_spacing=False, layout=make_layout()
    )
    np.testing.assert_allclose(surface.points[0, :, 0], [1.0, 3.0, 5.0])
    np.testing.assert_allclose(surface.points[0, :, 2], [3.0, 3.4, 3.0])
    np.testing.assert_allclose(surface.points[-1, :, 0], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(surface.points[-1, :, 1], [7.0, 7.0, 7.0])


def test_vertical_wing_maps_span_to_global_z_and_section_height_to_y():
    wing = make_wing(vertical=True)
    surface = rcaide_wing_to_sectioned_surface(
        wing, 2, 2, cosine_spacing=False, layout=make_layout()
    )
    np.testing.assert_allclose(surface.points[0, :, 1], [2.0, 2.4, 2.0])
    np.testing.assert_allclose(surface.points[-1, :, 2], [8.0, 8.0, 8.0])


def test_negative_side_requires_xz_symmetry():
    wing = make_wing(xz_symmetric=False)
    with pytest.raises(ValueError, match="negative-side"):
        rcaide_wing_to_sectioned_surface(
            wing, 2, 2, side="negative", layout=make_layout()
        )


def test_static_control_surface_deflections_follow_native_side_sign(monkeypatch):
    wing = make_wing()
    Aileron = type("Aileron", (), {})
    aileron = Aileron()
    aileron.deflection = 0.1
    aileron.span_fraction_start = 0.0
    aileron.span_fraction_end = 1.0
    aileron.chord_fraction = 0.3
    wing.control_surfaces = {"aileron": aileron}

    layout = make_layout()
    moved = SimpleNamespace(
        tag="aileron",
        leading_edge=False,
        fixed_points=np.array([True, False, False]),
    )
    for station in layout.stations:
        station.control_surfaces = [moved]
        station.span_fraction_start = 0.0
        station.span_fraction_end = 1.0

    calls = []

    def fake_span_coverage(*args):
        del args
        return 1.0

    def fake_apply(x, z, deflections):
        angle, _, _, fixed_points = deflections[0]
        result = np.array(z, copy=True)
        result[~fixed_points] += angle
        calls.append(float(angle))
        return x, result

    monkeypatch.setattr(
        rcaide_vlm,
        "_native_control_surface_helpers",
        lambda: (fake_apply, fake_span_coverage),
    )
    positive = rcaide_wing_to_sectioned_surface(
        wing, 2, 2, side="positive", layout=layout
    )
    negative = rcaide_wing_to_sectioned_surface(
        wing, 2, 2, side="negative", layout=layout
    )
    np.testing.assert_allclose(calls[:3], 0.1)
    np.testing.assert_allclose(calls[3:], -0.1)
    np.testing.assert_allclose(
        positive.points[:, 1:, 2] - negative.points[:, 1:, 2],
        0.2,
    )


def test_unsupported_symmetry_planes_are_rejected():
    wing = make_wing()
    wing.yz_plane_symmetric = True
    with pytest.raises(NotImplementedError, match="xz-plane symmetry only"):
        rcaide_wing_to_sectioned_surface(
            wing, 2, 2, layout=make_layout()
        )


def test_layout_station_count_must_match_panel_count():
    with pytest.raises(ValueError, match="station count"):
        rcaide_wing_to_sectioned_surface(
            make_wing(), 3, 2, layout=make_layout()
        )


def test_vertical_wing_negative_side_mirrors_local_height_and_origin():
    wing = make_wing(vertical=True)
    wing.origin = np.array([[1.0, 2.5, 3.0]])
    layout = make_layout()

    positive = rcaide_wing_to_sectioned_surface(
        wing, 2, 2, cosine_spacing=False, side="positive", layout=layout
    )
    negative = rcaide_wing_to_sectioned_surface(
        wing, 2, 2, cosine_spacing=False, side="negative", layout=layout
    )

    np.testing.assert_allclose(
        positive.points[:, :, 1] + negative.points[:, :, 1],
        0.0,
    )
    np.testing.assert_allclose(
        positive.points[:, :, 2], negative.points[:, :, 2]
    )


def test_bwb_vlm_surface_splits_at_first_non_bwb_segment():
    from collections import OrderedDict
    from cross_layout_morphing.adapters.rcaide_vehicle import split_bwb_vlm_surface
    from cross_layout_morphing.geometry.sections import SectionedSurface

    class Blended_Wing_Body_Fuselage_Segment:
        def __init__(self, eta):
            self.percent_span_location = eta

    class Segment:
        def __init__(self, eta):
            self.percent_span_location = eta

    wing = SimpleNamespace(
        tag="bwb_main_wing",
        segments=OrderedDict((
            ("body_root", Blended_Wing_Body_Fuselage_Segment(0.0)),
            ("body_mid", Blended_Wing_Body_Fuselage_Segment(0.1)),
            ("outer_root", Segment(0.2)),
            ("tip", Segment(1.0)),
        )),
    )
    span = np.linspace(0.0, 1.0, 6)
    curve = np.linspace(0.0, 1.0, 4)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")
    points = np.stack((span_mesh, curve_mesh, np.zeros_like(span_mesh)), axis=-1)
    source = SectionedSurface(span, curve, points)

    patches = split_bwb_vlm_surface(wing, source)

    np.testing.assert_allclose(patches["centerbody"].span_eta, [0.0, 1.0])
    np.testing.assert_allclose(
        patches["outer_wing"].span_eta, [0.0, 0.25, 0.5, 0.75, 1.0]
    )
    np.testing.assert_allclose(
        patches["centerbody"].points[-1], patches["outer_wing"].points[0]
    )
