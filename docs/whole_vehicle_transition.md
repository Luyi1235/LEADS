# Whole-vehicle 737/BWB topology relaxation

The nine canonical surfaces are two shared main-wing sides, two disappearing
horizontal-tail sides, one disappearing center fin, two appearing BWB fins
and two disappearing simplified fuselage lifting planes. Each inactive
endpoint holds a stationary copy of the component's present geometry rather
than a collapsed mesh. All birth/death profiles use cubic smoothstep.

This intentionally models a central-fin fade-out and a symmetric twin-fin
fade-in rather than splitting or duplicating a coincident central fin.
It does not prove physical fin attachment, collision freedom, OML continuity
or aerodynamic validity at intermediate fractions. The proxies are fixed at
their original positions. The common-wing morph uses unsplit native grids
to retain exact endpoint discretization; it is separate from the existing
four-patch C1-projected path. Combining those paths remains future work.

Use align_737_bwb_whole_vehicle with imported native AircraftGeometry
objects, or build_737_bwb_whole_vehicle_transition with planform-initialized
RCAIDE vehicles. evaluate(alpha, xp=jnp) returns fixed-shape coordinates
and weights. native_endpoint("737" or "BWB") reconstructs the active native
inventory with original component, symmetry and vortex-lift metadata for
host-side endpoint regression. It is deliberately not a differentiable
operation. Do not pass the complete canonical inventory to unweighted VLM:
inactive and partially active proxies would contribute incorrectly.

The validation script checks exact endpoint lattice reconstruction against
the already validated native-import bridge, and panel degeneracy at five
fractions. The activation-aware solver now applies the topology weights to the
native circulation system. The Mission adapter in
`cross_layout_morphing.adapters.rcaide_mission_morph` injects this morphed
distribution into RCAIDE's native no-surrogate aerodynamic evaluator and its
native neutral-point calculation. The next validation priority is reduced
system endpoint parity (737/BWB coefficients and neutral point), intermediate
morph aerodynamic continuity, and comparison against independent aerodynamic
references.

Run:

    python scripts/validate_whole_vehicle_transition.py
    python scripts/validate_morphed_geometry_mission.py
