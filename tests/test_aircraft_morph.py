"""Check that the two tail layouts stay attached in the transition."""

from VnV.Vehicles import Boeing_737, BWB

from tabs.visualize_geometry.aircraft_morph import build_aircraft_morph
from tabs.visualize_geometry.visualize_geometry import VisualizeGeometryWidget


def test_midpoint_has_no_detached_stabilizers():
    parts = build_aircraft_morph(
        VisualizeGeometryWidget._draw_vehicle, Boeing_737.vehicle_setup(), BWB.vehicle_setup()
    )

    def at_midpoint(part):
        mesh = part.mesh.triangulate()
        mesh.points = part.points_at(0.5)
        return mesh

    wings = [
        at_midpoint(part) for part in parts
        if part.group == "Wings" and part.lifecycle == "matched"
    ]
    fuselage = at_midpoint(next(part for part in parts if part.group == "Fuselages"))
    tails = [part for part in parts if part.group == "Wings" and part.lifecycle != "matched"]
    assert len(wings) == 2
    assert len(tails) == 5
    assert any(fuselage.collision(wing, contact_mode=1)[1] for wing in wings)
    for tail in tails:
        parents = [fuselage] if tail.lifecycle == "source" else wings
        surface = at_midpoint(tail)
        assert any(surface.collision(parent, contact_mode=1)[1] for parent in parents)
