# Geometry architecture

## Section-based surface representation

A SectionedSurface contains:

- span_eta: normalized spanwise section locations in [0, 1].
- curve_eta: normalized coordinate along each section curve in [0, 1].
- points: global coordinates with shape (n_span, n_curve, 3), where the final axis is (x, y, z).

The parameter grids must be strictly increasing and include both endpoints. All points on a given section must have consistent ordering and orientation between the two endpoint layouts.

The class represents one surface patch. A complete aircraft is represented by an AircraftGeometry containing stable, named SurfacePatch objects. Each patch has a physical role and an optional parent patch ID. Parent relationships describe organization only; they do not guarantee a watertight seam or geometric continuity.

See multi_patch_model.md for the multi-patch contract.

## Common-grid mapping

Two source layouts will generally have different station locations and point counts. Before morphing, each corresponding patch is resampled onto the same caller-defined span_eta and curve_eta grids using piecewise-linear interpolation.

This resampling is a NumPy preprocessing operation. The differentiable kernel starts after common-grid correspondence has been established. The current implementation therefore provides derivatives with respect to the morph parameter and aligned point arrays, but does not claim end-to-end differentiability through arbitrary CAD import or correspondence construction.

## Morphing kernel

For aligned point arrays P_A and P_B, the current kernel is:

    P(alpha) = P_A + alpha * (P_B - P_A),  alpha in [0, 1].

The kernel uses an injected array namespace. NumPy is the default; callers can pass jax.numpy to trace it with JAX. The scalar bounds are validated outside a JAX trace and should also be enforced by optimizer variable bounds.

morph_aircraft_points applies this operation independently to each matching patch and returns point arrays rather than SectionedSurface objects, avoiding NumPy conversion of JAX tracers.

## RCAIDE VLM adapter

The current adapter imports one side of an RCAIDE wing's native VLM camber-line lattice. It uses RCAIDE's wing_lattice_layout for station airfoil coordinates and reproduces the native spanwise station, chord, sweep, dihedral, twist, and origin transformations.

The adapter is intentionally limited to neutral control surfaces and xz-plane symmetry. Its result is an aerodynamic camber-line lattice, not a full-thickness outer-mold-line surface. An end-to-end node-by-node comparison with RCAIDE's native VLM distribution remains a required validation gate.

See rcaide_vlm_adapter.md for usage and restrictions.

## Geometry quality checks

Host-side NumPy checks report collapsed grid edges and degenerate quadrilateral panels. Tolerances scale with the surface bounding-box diagonal. The adjacent-panel normal alignment is reported as a diagnostic.

These checks do not detect non-adjacent self-intersections, establish watertightness, stitch patch boundaries, or prove aerodynamic validity. They are not differentiable constraints and must not be called inside a JAX trace.

See geometry_quality.md for the metrics and limitations.

## Explicit limitations

- Patch correspondence is prescribed by the caller; it is not automatically inferred.
- Patch edges are not automatically stitched or constrained to coincide.
- The current interpolation is linear in Cartesian coordinates and can create invalid intermediate shapes.
- There is no complete RCAIDE Vehicle importer/exporter yet.
- The wing adapter does not import fuselage or BWB centerbody geometry.
- No native VLM node comparison or aerodynamic coefficient validation has been completed.
- No Mission or optimizer integration exists yet.

A BWB is not merely a conventional wing with a stretched root chord. Its central lifting-body region must be represented with suitable body/wing surface patches and validated as an aerodynamic lifting surface.

## Next increments

1. Build fuselage and BWB centerbody importers with explicit patch-edge correspondence.
2. Compare the wing adapter's node coordinates against native RCAIDE VLM output.
3. Add patch seam, local orientation, and non-adjacent self-intersection checks.
4. Map the common patch arrays into a fixed-size VLM lattice and verify endpoint aerodynamic coefficients.
5. Add intermediate-layout aerodynamic derivatives, then Mission and optimizer integration.
