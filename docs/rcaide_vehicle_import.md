# RCAIDE Vehicle VLM patch importer

## Purpose

The vehicle importer assembles the supported native RCAIDE VLM surface
representations into one AircraftGeometry object while retaining the
component metadata required by a multi-surface VLM solve.

- Each wing is imported as a positive-side SectionedSurface, plus a
  negative-side surface when the wing is xz-plane symmetric.
- Main_Wing and other conventional lifting surfaces receive role wing.
- Horizontal_Tail receives role horizontal_tail.
- Vertical_Tail receives role vertical_tail; other vertical surfaces receive
  role vertical_wing.
- Blended_Wing_Body receives role blended_wing_body.
- Each fuselage is imported as positive and negative simplified fuseform VLM
  lifting-plane surfaces, assigned role fuselage_vlm_surface.

Every patch retains its source component ID, side, xz symmetry flag and
vortex_lift setting. Horizontal-tail flags are therefore not lost when the
vehicle is converted into sectioned geometry. Patch IDs are stable and
include component tags and side names.

Static numeric control-surface deflections on RCAIDE components are also
applied during import using the upstream VLM span-coverage and hinge-rotation
routines. The adapter preserves the native side-dependent sign conventions
for ailerons, rudders, flaperons, elevons and ruddervators. Dynamic JAX
deflection design variables are not yet exposed; the immediate next step is
to build and validate control-surface deflection modes for trim optimization.

## Usage

    from cross_layout_morphing.adapters import (
        rcaide_vehicle_to_vlm_geometry,
        rcaide_vehicle_vlm_patch_order,
    )

    geometry_737 = rcaide_vehicle_to_vlm_geometry(
        vehicle_737,
        n_spanwise_panels=24,
        n_chordwise_panels=8,
        cosine_spacing=True,
    )
    patch_order = rcaide_vehicle_vlm_patch_order(vehicle_737)

The patch-order helper follows the native generator's component order:
all wing sides in the vehicle's wing collection, then the positive and
negative fuselage lifting-plane sides. Pass this order to
sectioned_aircraft_to_vlm_distribution and MorphOptimizationProblem when
matching native VLM per-wing postprocessing.

For cross-layout preparation, request an explicit BWB split at a named segment:

    geometry_bwb = rcaide_vehicle_to_vlm_geometry(
        vehicle_bwb,
        n_spanwise_panels=48,
        n_chordwise_panels=12,
        split_bwb_vlm_surfaces=True,
        bwb_body_cutoff_segment_tag="Cabin_Wall",
    )

This produces stable IDs such as bwb_centerbody:main_wing:positive and
bwb_outer_wing:main_wing:positive (and the negative-side counterparts when
the BWB is xz-plane symmetric). The cutoff tag is matched case-insensitively
after removing punctuation, so it is consistent with the reference-case
tag-normalization rules. If no tag is supplied, the first ordinary Segment
after the BWB-specific fuselage segments is used as a structural fallback.

The reference inventory script can load the pinned VnV examples and print
patch IDs, roles, point-array shapes and coordinate bounds:

    python scripts/inspect_rcaide_vehicle_vlm_geometry.py --vehicle 737
    python scripts/inspect_rcaide_vehicle_vlm_geometry.py --vehicle bwb

## Native whole-vehicle VLM parity

The full component inventory is now exercised against the pinned native
RCAIDE solver:

    python scripts/validate_complete_vehicle_vlm.py --vehicle 737
    python scripts/validate_complete_vehicle_vlm.py --vehicle bwb

At the 24-by-8 test lattice, the 737's main wing, horizontal tail, vertical
tail and simplified fuselage lifting plane assemble into 1,344 panels. The
BWB's blended wing and twin vertical tails assemble into 768 panels. All
common VLM lattice fields and the total CLift, CDrag_induced and CM outputs
match native RCAIDE to floating-point roundoff in the tested subsonic case.

The BWB vertical-tail component has a nonzero lateral origin. RCAIDE mirrors
both the local vertical-tail coordinates and the component origin when
generating the negative xz-symmetric side. The importer follows that exact
convention; mirroring only local coordinates would incorrectly place both
fins on the same side of the aircraft.

## Important limitation: inventory is not correspondence

The importer records each reference vehicle's existing VLM surfaces. It does
not make the 737 and BWB patch sets compatible automatically.

The conventional 737 has a separate horizontal tail, a single vertical tail
and a simplified fuselage lifting plane. The BWB reference vehicle has no
horizontal tail, uses a pair of offset vertical tails, and represents its
centerbody as part of the Blended_Wing_Body wing component. These are genuine
topology differences, not just different point coordinates.

A separate correspondence and component-transition strategy is therefore
required before all appendages can participate in one differentiable
cross-layout morph. The current 737-to-BWB common-core morph deliberately
does not pretend that a fixed-topology interpolation can make a horizontal
tail disappear or turn one vertical tail into two without a transition model.

## Representation boundary

Wing and tail patches are VLM camber-line surfaces. Fuselage patches are the
simplified lifting-plane surfaces generated by RCAIDE's current fuseform VLM
routine. Neither representation is a full-thickness outer-mold-line aircraft
skin. The BWB centerbody remains part of the blended wing surface.

The pinned upstream fuseform generator also doubles the negative-side
fuselage lifting-plane area in its metadata due to an accumulator not being
reset between symmetry passes. The project adapter calculates the correct
per-side area; the validation report identifies and corrects this native
metadata defect for comparison. It is not silently copied into project
geometry.
