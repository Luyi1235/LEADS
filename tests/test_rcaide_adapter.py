import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from cross_layout_morphing import make_layout, update_rcaide_wing
from cross_layout_morphing.rcaide_adapter import to_rcaide_wing


class _FakeSegment:
    def __init__(self):
        self.sweeps = SimpleNamespace(leading_edge=None, quarter_chord=None)
        self.origin = [[0.0, 0.0, 0.0]]
        self.percent_span_location = 0.0
        self.root_chord_percent = 0.0
        self.twist = 0.0
        self.thickness_to_chord = 0.0
        self.dihedral_outboard = 0.0
        self.airfoil = None


class _FakeWing:
    def __init__(self):
        self.tag = "wing"
        self.segments = []
        self.spans = SimpleNamespace(projected=0.0, total=0.0)
        self.chords = SimpleNamespace(root=0.0, tip=0.0, mean_geometric=0.0, mean_aerodynamic=0.0)
        self.areas = SimpleNamespace(
            reference=0.0, projected=0.0, planform=0.0, exposed=0.0, front_projected=0.0
        )
        self.sweeps = SimpleNamespace(leading_edge=None, quarter_chord=None)
        self.twists = SimpleNamespace(root=0.0, tip=0.0)
        self.origin = None

    def append_segment(self, segment):
        self.segments.append(segment)


def _fake_rcaide_modules(monkeypatch):
    names = [
        "RCAIDE",
        "RCAIDE.Library",
        "RCAIDE.Library.Components",
        "RCAIDE.Library.Components.Wings",
        "RCAIDE.Library.Components.Wings.Main_Wing",
        "RCAIDE.Library.Components.Wings.Segments",
        "RCAIDE.Library.Components.Wings.Segments.Segment",
    ]
    for name in names:
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(
        sys.modules["RCAIDE.Library.Components.Wings.Main_Wing"],
        "Main_Wing",
        _FakeWing,
        raising=False,
    )
    monkeypatch.setattr(
        sys.modules["RCAIDE.Library.Components.Wings.Segments.Segment"],
        "Segment",
        _FakeSegment,
        raising=False,
    )


def _layout(chord=(4.0, 2.0, 1.0)):
    return make_layout(
        eta=[0.0, 0.5, 1.0],
        leading_edge_x=[0.0, 1.0, 2.0],
        leading_edge_z=[0.0, 0.1, 0.2],
        chord=chord,
        twist=[0.02, 0.0, -0.03],
        thickness_to_chord=[0.14, 0.12, 0.10],
        span=20.0,
        symmetric=True,
    )


def test_adapter_builds_fixed_section_topology_and_maps_rcaide_fields(monkeypatch):
    _fake_rcaide_modules(monkeypatch)
    wing = to_rcaide_wing(_layout(), tag="test_wing")

    assert wing.tag == "test_wing"
    assert len(wing.segments) == 3
    assert wing.spans.projected == pytest.approx(20.0)
    assert wing.areas.reference == pytest.approx(45.0)
    assert wing.aspect_ratio == pytest.approx(400.0 / 45.0)
    np.testing.assert_allclose([s.root_chord_percent for s in wing.segments], [1.0, 0.5, 0.25])
    np.testing.assert_allclose(
        [s.percent_span_location for s in wing.segments], [0.0, 0.5, 1.0]
    )
    np.testing.assert_allclose(wing.segments[1].origin[0], [1.0, 5.0, 0.1])
    assert wing.segments[0].sweeps.leading_edge == pytest.approx(np.arctan2(1.0, 5.0))


def test_adapter_updates_numeric_values_without_changing_topology(monkeypatch):
    _fake_rcaide_modules(monkeypatch)
    wing = to_rcaide_wing(_layout())
    updated = update_rcaide_wing(wing, _layout(chord=(5.0, 3.0, 1.5)))

    assert updated is wing
    assert len(wing.segments) == 3
    assert wing.chords.root == pytest.approx(5.0)
    np.testing.assert_allclose([s.root_chord_percent for s in wing.segments], [1.0, 0.6, 0.3])


def test_adapter_rejects_segment_count_changes(monkeypatch):
    _fake_rcaide_modules(monkeypatch)
    wing = to_rcaide_wing(_layout())
    short_layout = make_layout(
        eta=[0.0, 1.0], leading_edge_x=[0.0, 1.0], chord=[4.0, 1.0], span=20.0
    )
    with pytest.raises(ValueError, match="changing segment count"):
        update_rcaide_wing(wing, short_layout)
