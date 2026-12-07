# Topology-aware patch activation

## Why this layer is needed

The existing common-core morph is deliberately fixed-topology: both endpoint
AircraftGeometry objects must contain the same canonical patch IDs, roles,
parent relationships and parameter grids. That constraint keeps array shapes
stable for JAX, but it does not by itself represent components that appear,
disappear, split or merge.

The 737/BWB reference pair makes this limitation concrete. The conventional
737 has a horizontal tail and one vertical tail, while the BWB reference
vehicle has no conventional horizontal tail and has two offset vertical tails.
Those appendage topologies are not made equivalent by interpolating the main
lifting surfaces.

## API

PatchLifecycle defines a dimensionless participation weight for one
canonical patch:

- source_weight: participation at alpha = 0.
- target_weight: participation at alpha = 1.
- fade_start and fade_end: interval over which the transition occurs.
- easing: smoothstep (default) or linear.

TopologyTransition contains exactly one lifecycle for every canonical patch.
topology_aware_morph_aircraft_points returns both the fixed-shape morphed
point arrays and a mapping of patch activation weights.

Example:

```python
from cross_layout_morphing.geometry.topology import (
    PatchLifecycle,
    TopologyTransition,
    topology_aware_morph_aircraft_points,
)

transition = TopologyTransition({
    "main_wing": PatchLifecycle("main_wing"),
    "horizontal_tail": PatchLifecycle(
        "horizontal_tail", source_weight=1.0, target_weight=0.0,
        fade_start=0.75, fade_end=1.0,
    ),
    "vertical_tail_left": PatchLifecycle(
        "vertical_tail_left", source_weight=0.5, target_weight=1.0,
    ),
    "vertical_tail_right": PatchLifecycle(
        "vertical_tail_right", source_weight=0.5, target_weight=1.0,
    ),
})

state = topology_aware_morph_aircraft_points(
    aligned_737, aligned_bwb, alpha, transition, xp=jnp,
)
points = state.points
weights = state.activation_weights
```

The example's half-weights at the conventional endpoint are only a possible
load-partition convention for an explicitly constructed pair of virtual
canonical patches. They are not an automatic or validated 737-to-BWB tail
mapping. A researcher must construct valid endpoint proxy surfaces and
justify the correspondence and weights.

## Important contract

1. Every canonical patch still has a valid SectionedSurface at both endpoints.
   If a physical component is absent at one endpoint, provide an explicit
   proxy/continuation surface for that endpoint. This avoids zero-area or
   NaN-producing placeholder meshes inside the differentiable path.
2. Activation weights are not coordinate scale factors. Do not multiply
   points by the weight; doing so would collapse geometry and create
   degenerate panels. Keep geometry and participation separate.
3. The current module computes activation profiles only. The native RCAIDE VLM
   system solve does not yet consume these weights. A subsequent adapter step
   must define how inactive/partially active patches enter the aerodynamic
   influence matrix and force aggregation; multiplying final aircraft
   coefficients by a patch weight is not a substitute for that coupling.
4. Split/merge mappings must be explicit. For a single-to-twin fin transition,
   create two canonical patch IDs and provide non-overlapping, physically
   justified endpoint proxy geometries. This module does not infer mirroring,
   partition surfaces, or repair intersections.
5. Geometry continuity, self-intersection, mesh quality, trim and structural
   constraints must still be checked independently at intermediate alpha.

## Why not SDF yet?

The current RCAIDE bridge operates primarily on VLM camber/lifting surfaces,
which are open sheets rather than watertight solids. A signed-distance field
for a sheet does not uniquely encode the intended aircraft volume, and
smooth-union operations on such sheets would not automatically preserve the
native VLM panel topology or its aerodynamic boundary conditions.

The current sequence is therefore:

1. Keep fixed-size sectioned patches for the differentiable aerodynamic path.
2. Add explicit component lifecycle/activation for topology changes.
3. Integrate activation into the VLM influence/force assembly and validate it.
4. Build full-thickness OML and closed-body representations.
5. Revisit SDF/level-set methods for local volume fusion, component birth/death,
   and topology repair once a closed-volume representation is available.

This is a staged architecture decision, not a claim that SDF is unsuitable in
general. SDF may become valuable for full-OML topology transitions, but it
should not replace the current validated camber-surface representation before
the required volume geometry exists.
