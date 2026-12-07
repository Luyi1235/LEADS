# Multi-patch aircraft geometry model

## Purpose

A conventional tube-and-wing aircraft and a blended-wing-body aircraft do not share a one-to-one main-wing surface. The conventional aircraft has a distinct fuselage and wing, while the BWB reference model uses a Blended_Wing_Body component whose centerbody and outer lifting regions are represented through its segment hierarchy.

The project therefore represents an aircraft as a collection of stable, named surface patches rather than forcing the entire aircraft into one SectionedSurface.

## Data model

- SectionedSurface: fixed-grid point array with shape (n_span, n_curve, 3).
- SurfacePatch: stable patch_id, physical role, sectioned surface, and optional parent_id.
- AircraftGeometry: immutable mapping from patch IDs to SurfacePatch objects.

Example patch IDs include:

- fuselage
- centerbody
- left_wing
- right_wing
- horizontal_tail
- vertical_tail

Patch IDs are sorted to provide deterministic iteration order. Parent relationships are checked for missing nodes and cycles. The parent relation describes organization only; it does not establish a watertight seam or a shared mesh boundary. Explicit seam declarations can now be used either to measure gaps, project node-matched boundaries to a shared midpoint, or form a differentiable penalty in an optimization objective.

## Correspondence and morphing

The two endpoint aircraft must contain exactly the same patch IDs. Corresponding patches must have the same role and parent ID, and must use identical spanwise and section-curve parameter grids.

Each patch may use a different grid resolution from other patches. The resample_aircraft_geometry helper accepts one target grid pair per patch. It should be called for each endpoint with the same target grid mapping.

The numerical operation is applied independently to each aligned patch:

    P_patch(alpha) = P_patch,A + alpha * (P_patch,B - P_patch,A)

morph_aircraft_points returns a dictionary of patch point arrays. It deliberately does not construct SectionedSurface objects because a JAX tracer must not be converted back to NumPy during a differentiated evaluation.

## JAX boundary

AircraftGeometry, SurfacePatch, patch IDs, roles, parent relationships, and parameter grids are host-side/static metadata. The point arrays produced by morph_aircraft_points are the dynamic numerical values. The function accepts an array namespace such as jax.numpy and is designed to be closed over by a JAX objective.

The scalar morph parameter bounds are not checked inside the JAX trace. Enforce 0 <= alpha <= 1 through host-side validation and optimizer variable bounds.

## Current limitations

- Patch correspondence is prescribed by the caller; it is not automatically discovered.
- Patch edges are not automatically stitched. Explicit PatchSeam declarations can be passed to the optional midpoint projection when both edge parameter grids match node-for-node. Open endpoints are moved by half their pointwise gap on each side; endpoint corrections must be reviewed.
- Parent-child relationships do not guarantee geometric continuity.
- The RCAIDE wing adapter imports native VLM camber-line nodes for each explicit side.
- The fuselage adapter imports RCAIDE’s simplified horizontal VLM lifting plane; it is not a full-thickness fuselage skin or OML surface.
- The BWB adapter can split its VLM camber surface at a named native segment into centerbody and outer-wing patches.
- Native node and solver-input field parity has passed for the pinned 737 and BWB reference wings; full aerodynamic coefficient parity remains to be established.
- Linear interpolation can produce invalid intermediate geometry; quality metrics do not yet detect self-intersections.
- The seam projection closes only declared VLM boundary polylines. It does not enforce tangent continuity or full-thickness OML watertightness.

## Next integration step

Validate the corrected inboard-wing/centerbody and outer-wing correspondence at both endpoints, then run the native RCAIDE VLM solver on the morphed fixed-topology lattice. Keep the separate conventional fuselage lifting-plane contribution explicit in any full-aircraft comparison. Full-thickness OML continuity, self-intersection checks and optimizer convergence remain separate gates.
