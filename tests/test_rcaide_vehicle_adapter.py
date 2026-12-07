from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest

import cross_layout_morphing.adapters.rcaide_vehicle as vehicle_adapter
from cross_layout_morphing.geometry.sections import SectionedSurface


def make_surface(offset=0.0):
    span = np.linspace(0.0, 1.0, 3)
    curve = np.linspace(0.0, 1.0, 4)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")
    points = np.stack(
        (
            span_mesh + offset,
            curve_mesh,
            span_mesh * 0.0,
        ),
        axis=-1,
    )
    return SectionedSurface(span, curve, points)


def test_vehicle_importer_builds_stable_wing_and_fuselage_patch_ids(monkeypatch):
    wing = SimpleNamespace(tag="main_wing", xz_plane_symmetric=True)
    fuselage = SimpleNamespace(tag="fuselage")
    vehicle = SimpleNamespace(
        tag="737_reference",
        wings=[wing],
        fuselages=[fuselage],
    )

    def fake_wing_import(component, n_sw, n_cw, *, cosine_spacing, side):
        return make_surface(0.0 if side == "positive" else 1.0)

    def fake_fuselage_import(component, n_sw, n_cw, *, cosine_spacing):
        return {
            "positive": make_surface(2.0),
            "negative": make_surface(3.0),
        }

    monkeypatch.setattr(
        vehicle_adapter, "rcaide_wing_to_sectioned_surface", fake_wing_import
    )
    monkeypatch.setattr(
        vehicle_adapter, "rcaide_fuselage_to_sectioned_surfaces",
        fake_fuselage_import,
    )

    geometry = vehicle_adapter.rcaide_vehicle_to_vlm_geometry(vehicle, 8, 4)

    assert geometry.name == "737_reference"
    assert geometry.patch_ids == (
        "fuselage:fuselage:negative",
        "fuselage:fuselage:positive",
        "wing:main_wing:negative",
        "wing:main_wing:positive",
    )
    assert geometry.patches["wing:main_wing:positive"].role == "wing"
    assert (
        geometry.patches["fuselage:fuselage:positive"].role
        == "fuselage_vlm_surface"
    )


def test_vehicle_importer_labels_blended_wing_body_distinctly(monkeypatch):
    BlendedWingBody = type("Blended_Wing_Body", (), {})
    wing = BlendedWingBody()
    wing.tag = "main_wing"
    wing.xz_plane_symmetric = True
    vehicle = SimpleNamespace(tag="bwb_reference", wings=[wing], fuselages=[])

    monkeypatch.setattr(
        vehicle_adapter,
        "rcaide_wing_to_sectioned_surface",
        lambda *args, **kwargs: make_surface(),
    )
    geometry = vehicle_adapter.rcaide_vehicle_to_vlm_geometry(vehicle, 8, 4)
    assert geometry.patches["wing:main_wing:positive"].role == "blended_wing_body"


def test_vehicle_importer_rejects_empty_vehicle_and_missing_tags():
    with pytest.raises(ValueError, match="no importable"):
        vehicle_adapter.rcaide_vehicle_to_vlm_geometry(
            SimpleNamespace(tag="empty", wings=[], fuselages=[]),
            8,
            4,
        )

    wing = SimpleNamespace(xz_plane_symmetric=False)
    with pytest.raises(ValueError, match="non-empty tag"):
        vehicle_adapter.rcaide_vehicle_to_vlm_geometry(
            SimpleNamespace(tag="bad", wings=[wing], fuselages=[]),
            8,
            4,
        )


def test_vehicle_importer_validates_panel_counts():
    with pytest.raises(ValueError, match="panel counts must be positive"):
        vehicle_adapter.rcaide_vehicle_to_vlm_geometry(
            SimpleNamespace(tag="empty", wings=[], fuselages=[]),
            0,
            4,
        )


def test_vehicle_importer_splits_bwb_at_explicit_segment_tag(monkeypatch):
    BlendedSegment = type("Blended_Wing_Body_Fuselage_Segment", (), {})
    OrdinarySegment = type("Segment", (), {})
    root = BlendedSegment()
    root.tag = "body_root"
    root.percent_span_location = 0.0
    cabin_wall = BlendedSegment()
    cabin_wall.tag = "Cabin_Wall"
    cabin_wall.percent_span_location = 0.2
    fuel_wall = OrdinarySegment()
    fuel_wall.tag = "Fuel_Wall"
    fuel_wall.percent_span_location = 0.25

    BlendedWingBody = type("Blended_Wing_Body", (), {})
    wing = BlendedWingBody()
    wing.tag = "main_wing"
    wing.xz_plane_symmetric = True
    wing.segments = OrderedDict(
        (("body_root", root), ("Cabin_Wall", cabin_wall), ("Fuel_Wall", fuel_wall))
    )
    vehicle = SimpleNamespace(tag="bwb_reference", wings=[wing], fuselages=[])

    monkeypatch.setattr(
        vehicle_adapter,
        "rcaide_wing_to_sectioned_surface",
        lambda *args, **kwargs: make_surface(),
    )
    geometry = vehicle_adapter.rcaide_vehicle_to_vlm_geometry(
        vehicle,
        8,
        4,
        split_bwb_vlm_surfaces=True,
        bwb_body_cutoff_segment_tag="cabin_wall",
    )

    assert geometry.patch_ids == (
        "bwb_centerbody:main_wing:negative",
        "bwb_centerbody:main_wing:positive",
        "bwb_outer_wing:main_wing:negative",
        "bwb_outer_wing:main_wing:positive",
    )
    center = geometry.patches["bwb_centerbody:main_wing:positive"].surface
    outer = geometry.patches["bwb_outer_wing:main_wing:positive"].surface
    np.testing.assert_allclose(center.points[-1], outer.points[0])
    np.testing.assert_allclose(center.points[-1, :, 0], 0.2)


def test_vehicle_importer_rejects_unknown_bwb_cutoff_tag(monkeypatch):
    BlendedWingBody = type("Blended_Wing_Body", (), {})
    wing = BlendedWingBody()
    wing.tag = "main_wing"
    wing.xz_plane_symmetric = False
    root = SimpleNamespace(tag="root", percent_span_location=0.0)
    tip = SimpleNamespace(tag="tip", percent_span_location=1.0)
    wing.segments = OrderedDict((("root", root), ("tip", tip)))
    vehicle = SimpleNamespace(tag="bwb_reference", wings=[wing], fuselages=[])
    monkeypatch.setattr(
        vehicle_adapter,
        "rcaide_wing_to_sectioned_surface",
        lambda *args, **kwargs: make_surface(),
    )

    with pytest.raises(ValueError, match="Expected exactly one BWB segment"):
        vehicle_adapter.rcaide_vehicle_to_vlm_geometry(
            vehicle,
            8,
            4,
            split_bwb_vlm_surfaces=True,
            bwb_body_cutoff_segment_tag="missing",
        )


def test_vehicle_importer_distinguishes_horizontal_and_vertical_tails(monkeypatch):
    HorizontalTail = type("Horizontal_Tail", (), {})
    VerticalTail = type("Vertical_Tail", (), {})
    horizontal = HorizontalTail()
    horizontal.tag = "horizontal_stabilizer"
    horizontal.xz_plane_symmetric = True
    horizontal.vertical = False
    horizontal.vortex_lift = True
    vertical = VerticalTail()
    vertical.tag = "vertical_stabilizer"
    vertical.xz_plane_symmetric = False
    vertical.vertical = True
    vertical.vortex_lift = False
    vehicle = SimpleNamespace(
        tag="737_reference",
        wings=[horizontal, vertical],
        fuselages=[],
    )
    monkeypatch.setattr(
        vehicle_adapter,
        "rcaide_wing_to_sectioned_surface",
        lambda *args, **kwargs: make_surface(),
    )

    geometry = vehicle_adapter.rcaide_vehicle_to_vlm_geometry(vehicle, 8, 4)
    horizontal_patch = geometry.patches[
        "wing:horizontal_stabilizer:positive"
    ]
    vertical_patch = geometry.patches[
        "wing:vertical_stabilizer:positive"
    ]
    assert horizontal_patch.role == "horizontal_tail"
    assert horizontal_patch.component_id == "wing:horizontal_stabilizer"
    assert horizontal_patch.side == "positive"
    assert horizontal_patch.symmetric is True
    assert horizontal_patch.vortex_lift is True
    assert vertical_patch.role == "vertical_tail"
    assert vertical_patch.symmetric is False


def test_native_patch_order_keeps_wing_sides_before_fuselage_sides():
    symmetric_wing = SimpleNamespace(
        tag="main_wing",
        xz_plane_symmetric=True,
    )
    single_side_tail = SimpleNamespace(
        tag="vertical_stabilizer",
        xz_plane_symmetric=False,
    )
    fuselage = SimpleNamespace(tag="fuselage")
    vehicle = SimpleNamespace(
        wings=[symmetric_wing, single_side_tail],
        fuselages=[fuselage],
    )
    assert vehicle_adapter.rcaide_vehicle_vlm_patch_order(vehicle) == (
        "wing:main_wing:positive",
        "wing:main_wing:negative",
        "wing:vertical_stabilizer:positive",
        "fuselage:fuselage:positive",
        "fuselage:fuselage:negative",
    )
