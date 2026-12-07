# Geometry architecture

## Section-based surface representation

A SectionedSurface contains:

- span_eta: normalized station locations in [0, 1].
- curve_eta: normalized coordinate along each station curve in [0, 1].
- points: global coordinates with shape (n_span, n_curve, 3), where the final axis is (x, y, z).

The parameter grids must be strictly increasing and include both endpoints. All points on a given section must have consistent ordering and orientation between the two endpoint layouts.

The class represents one surface patch. A complete aircraft is represented by an AircraftGeometry containing stable, named SurfacePatch objects. Each patch has a physical role and an optional parent patch ID. Parent relationships describe organization only; they do not guarantee a watertight seam or geometric continuity.

See multi_patch_model.md for the multi-patch contract.

## Common-grid mapping

Two source layouts will generally have different station locations and point counts. Before morphing, each corresponding patch is resampled onto the same caller-defined span_eta and curve_eta grids using piecewise-linear interpolation.

This resampling is a NumPy preprocessing operation. The differentiable kernel starts after common-grid correspondence has been established. The current implementation therefore provides derivatives with respect to the morph parameter and aligned point arrays, but does not claim end-to-end differentiability through arbitrary CAD import or correspondence construction.

## Spanwise partitioning

slice_sectioned_surface extracts one source interval and reparameterizes it locally onto [0, 1]. partition_sectioned_surface creates named, contiguous intervals covering a full surface. These functions allow a single BWB VLM surface to be divided into centerbody and outer-wing regions before defining the canonical cross-layout patch map.

Partition boundaries are explicit user inputs. They are not inferred from component tags, and the resulting seams are not automatically stitched or guaranteed to be smooth.

See patch_partitioning.md for usage and limitations.

## Explicit cross-layout correspondence

PatchSource selects a source patch, span interval, and optional orientation reversals. PatchCorrespondence maps one canonical patch to a selected region in each endpoint aircraft and specifies fixed span/curve resolutions. build_corresponding_aircraft_pair constructs two AircraftGeometry objects with matching patch IDs, roles, parent metadata and parameter grids.

This enables a researcher to hypothesize that, for example, the 737 fuselage VLM lifting plane corresponds to the BWB centerbody region, while the 737 wing outboard region corresponds to the BWB outer wing. The correspondence is not inferred automatically and must be physically justified and validated.

The reference-case helper derives provisional cutoffs from the pinned vehicle examples: the 737 fuselage half-width divided by its wing semi-span, and the BWB Cabin_Wall segment's percent_span_location. These are source-derived starting points, not validated seam locations.

Slicing, orientation and resampling happen before the JAX trace. The aligned point arrays can then be passed to morph_aircraft_points.

See cross_layout_correspondence.md and 737_bwb_reference_case.md for the API and reference setup.

## Morphing kernel

For aligned point arrays P_A and P_B, the current kernel is:

    P(alpha) = P_A + alpha * (P_B - P_A),  alpha in [0, 1].

The kernel uses an injected array namespace. NumPy is the default; callers can pass jax.numpy to trace it with JAX. The scalar bounds are validated outside a JAX trace and should also be enforced by optimizer variable bounds.

morph_aircraft_points applies this operation independently to each matching patch and returns point arrays rather than SectionedSurface objects, avoiding NumPy conversion of JAX tracers.

## Sectioned patch to RCAIDE VLM lattice bridge

sectioned_aircraft_to_vlm_distribution assembles RCAIDE-style VLM panel,
vortex, collocation, normal, strip and topology fields directly from aligned
SectionedSurface patches. Both sides of a symmetric aircraft are explicit
patches; no mirrored surface is silently generated. The panel topology and
strip indexing remain fixed while the supplied point arrays may be NumPy or
JAX values.

The bridge returns a Data-like mapping suitable for the pinned RCAIDE VLM
solver's VD argument. The solver still receives a native geometry object for
reference area/chord/span, center of gravity and network metadata. Those
reference quantities must be made consistent with the current morphed
geometry by the caller. Native node/VD parity and full aerodynamic coefficient
validation are still required before optimization use.

See sectioned_vlm_bridge.md for the field contract and usage.

## RCAIDE VLM wing adapter

The wing adapter imports one side of an RCAIDE wing's native VLM camber-line lattice. It uses RCAIDE's wing_lattice_layout for station airfoil coordinates and reproduces the native spanwise station, chord, leading-edge sweep, dihedral, twist, symmetry and origin transformations.

A separate native parity utility calls RCAIDE's own generate_wing_vortex_distribution and compares every imported node. The lightweight CI suite tests the comparison logic; the native integration script must be run with the pinned RCAIDE source installed.

The adapter is intentionally limited to neutral control surfaces and xz-plane symmetry. Its result is an aerodynamic camber-line lattice, not a full-thickness outer-mold-line surface.

See rcaide_vlm_adapter.md for usage and restrictions.

## RCAIDE fuselage VLM adapter

The fuselage adapter calls RCAIDE's native generate_fuseform_vortex_distribution and extracts its positive- and negative-side node arrays into SectionedSurface objects.

This is specifically the simplified aerodynamic lifting-plane representation produced by the pinned RCAIDE VLM routine. It is not the fuselage's physical outer-mold-line skin. The current native fuseform routine uses fuselage-level length, width, fineness and origin quantities to create this lifting plane; it does not loft the detailed fuselage segment cross-sections into a full body surface.

The adapter preserves the native nodes instead of approximating the fuselage shape. Actual fuselage skin import from segment cross-sections is a separate geometry task.

See rcaide_fuselage_adapter.md for details.

## RCAIDE Vehicle patch inventory

The vehicle importer assembles all supported wing and fuselage VLM surfaces into an AircraftGeometry with explicit patch IDs and roles. It is an inventory of the native aerodynamic model, not a correspondence solver.

The conventional 737 and BWB patch sets are intentionally not treated as morph-compatible yet. The 737 has separate fuselage and wing components; the BWB uses a Blended_Wing_Body wing whose segment hierarchy includes its centerbody and outer lifting regions. The explicit correspondence builder and reference-case helper can map these differing organizations, but the actual cut locations and seams still need validation.

See rcaide_vehicle_import.md for usage and current limitations.

## Geometry quality checks

Host-side NumPy checks report collapsed grid edges and degenerate quadrilateral panels. Tolerances scale with the surface bounding-box diagonal. The adjacent-panel normal alignment is reported as a diagnostic.

These checks do not detect non-adjacent self-intersections, establish watertightness, stitch patch boundaries, or prove aerodynamic validity. They are not differentiable constraints and must not be called inside a JAX trace.

See geometry_quality.md for the metrics and limitations.

## Explicit limitations

- Patch correspondence is explicit and researcher-defined; it is not automatically inferred.
- The current correspondence builder guarantees array topology, not physical equivalence.
- The 737/BWB reference pair is provisional; no patch seam compatibility has been demonstrated.
- Patch edges are not automatically stitched. Optional midpoint projection
  and soft seam penalties are available only for explicitly declared,
  node-compatible VLM boundaries.
- The current interpolation is linear in Cartesian coordinates and can create invalid intermediate shapes.
- There is no complete physical RCAIDE Vehicle importer/exporter yet.
- The wing adapter imports VLM camber-line nodes; the fuselage adapter imports RCAIDE's simplified VLM lifting plane.
- No actual full-thickness fuselage or BWB centerbody outer-mold-line importer exists yet.
- The sectioned VLM lattice bridge has synthetic geometry and JAX-gradient coverage, but native RCAIDE VD parity and aerodynamic coefficient validation have not been completed.
- No Mission or optimizer integration exists yet.

A BWB is not merely a conventional wing with a stretched root chord. Its central lifting-body region must be represented with suitable body/wing surface patches and validated as an aerodynamic lifting surface.

## Next increments

1. Run native node parity for the 737 and BWB wing lattices.
2. Validate the fuselage adapter against the native 737 fuseform VLM output.
3. Run the preparation script on the pinned RCAIDE models and review measured patch-edge residuals, endpoint corrections and overlap for the provisional 737/BWB correspondence.
4. Decide whether the source surfaces need trimming or additional subpatches.
5. Validate the seam projection against the real 737/BWB reference geometry,
   then add local orientation and non-adjacent self-intersection checks.
6. Map common patch arrays into a fixed-size VLM lattice and verify endpoint aerodynamic coefficients.
7. Add intermediate-layout aerodynamic derivatives, then Mission and optimizer integration.
