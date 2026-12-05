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

Patch IDs are sorted to provide deterministic iteration order. Parent relationships are checked for missing nodes and cycles. The parent relation describes organization only; it does not establish a watertight seam or a shared mesh boundary.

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
- Patch edges are not automatically stitched or constrained to coincide.
- Parent-child relationships do not guarantee geometric continuity.
- The representation is not yet an RCAIDE Vehicle importer/exporter.
- No VLM lattice conversion, aerodynamic comparison, or mission analysis is performed by this module.
- Linear interpolation can produce invalid intermediate geometry; geometry-quality and intersection checks are still required.

## Next integration step

Build a reference importer for the RCAIDE 737 and BWB examples. For lifting surfaces, use RCAIDE's native wing_lattice_layout as the source of fixed station and camber-line correspondence, then validate the generated patch coordinates against the native VLM lattice before using them in optimization.
