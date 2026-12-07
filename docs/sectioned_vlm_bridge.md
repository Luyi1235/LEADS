# Sectioned multi-patch to RCAIDE VLM bridge

## Purpose

The bridge converts fixed-topology SectionedSurface patches into the panel,
horseshoe-vortex, collocation-point, normal, strip and indexing fields consumed
by the pinned RCAIDE VLM implementation. It allows the morphing kernel to
supply dynamic point arrays while keeping panel counts and strip topology
fixed.

## Build a VLM distribution

    from cross_layout_morphing.geometry.aircraft import morph_aircraft_points
    from cross_layout_morphing.adapters import (
        sectioned_aircraft_to_vlm_distribution,
    )

    points = morph_aircraft_points(
        aligned_737, aligned_bwb, alpha, xp=jnp
    )
    VD = sectioned_aircraft_to_vlm_distribution(
        aligned_737,
        points,
        n_cases=1,
        xp=jnp,
    )

    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM import VLM
    results = VLM(conditions, settings, vehicle, VD=VD)

The returned VLMDistribution supports both mapping and attribute access.
Its case-indexed arrays follow the leading flow-case dimension expected by
RCAIDE. n_cases must match the number of cases in conditions.

## Geometry and topology contract

- Each SectionedSurface is one explicit lifting patch.
- Both sides of an xz-symmetric aircraft component are supplied as separate
  patches. Component identity, side, symmetry and vortex-lift metadata are
  retained on SurfacePatch.
- Points are ordered root-to-tip along span and leading-edge-to-trailing-edge
  along each section curve.
- Patch IDs are deterministic and sorted by default. Pass patch_order to
  sectioned_aircraft_to_vlm_distribution when native RCAIDE component order
  is required. The public rcaide_vehicle_vlm_patch_order(vehicle) helper
  returns wing-side patches followed by fuselage-side patches in the exact
  order used by the pinned native generator.
- The builder creates panel corners, quarter-chord bound-vortex endpoints,
  three-quarter-chord collocation endpoints, panel normals, strip chord,
  tangent incidence, chordwise/spanwise breaks and panel/surface IDs.
- Horizontal-tail flags are retained per VLM surface, so RCAIDE's
  horizontal_tail_dynamic_pressure_ratio is applied to the correct strips.
- Vertical-tail/component symmetry metadata is retained per physical
  component. The VLM's vortex_lift flags are retained per VLM surface.
- Patch planform area is assembled as the sum of local strip chord times
  projected span increment. Vertical-tail roles use the Z span coordinate;
  other roles use the Y span coordinate.
- The simplified fuselage lifting-plane patches imported with role
  fuselage_vlm_surface are supported. A generic role=fuselage denoting a
  complete fuselage skin is not supported; the adapter does not construct
  full circumferential body panels.
- Static numeric control-surface deflections stored on the RCAIDE wing are
  applied with RCAIDE's native span-coverage and hinge-rotation routines
  before the SectionedSurface is created. This includes side-dependent
  aileron/rudder/elevon sign conventions. Dynamic JAX control-deflection
  design variables are not yet exposed by the optimizer.

## RCAIDE geometry object and reference quantities

VLM receives both VD and a geometry object. The geometry object supplies
reference_area, reference_chord, reference_span, mass_properties.center_of_gravity
and network metadata. The lattice builder does not infer standard aircraft
reference quantities from the sum of all patch areas.

NativeRCAIDEVLMObjective can accept a reference_geometry_provider callable
that returns (area, span, chord) in the active NumPy/JAX namespace. This is
important for whole-aircraft cases: the reference area is normally the main
wing/BWB reference area, not the sum of main wing, tails and fuselage lifting
planes. When an AircraftGeometry is supplied, the objective groups mirrored
patch sides into physical wing components and excludes simplified fuselage
lifting planes from geometry.wings, matching RCAIDE's native postprocessing.

The current bridge is intended for clean, subsonic, fixed-topology VLM cases
without wing-on-rotor wake coupling. Geometry-derived lattice fields follow
the supplied NumPy/JAX namespace; discrete topology and strip metadata remain
static arrays because the pinned RCAIDE solver uses NumPy indexing and repeat
operations for those fields.

## Whole-vehicle native validation

The integration script compares all common native VLM lattice fields,
topology, component ordering, reference areas and the final aerodynamic
coefficients for the pinned 737 and BWB example vehicles:

    python scripts/validate_complete_vehicle_vlm.py --vehicle 737
    python scripts/validate_complete_vehicle_vlm.py --vehicle bwb

At the tested 24-spanwise by 8-chordwise discretization:

- The 737 uses seven surfaces and 1,344 panels: two main-wing sides, two
  horizontal-tail sides, one vertical tail, and two simplified fuselage
  lifting-plane sides.
- The BWB uses four surfaces and 768 panels: two blended-wing sides and two
  vertical-tail sides.
- CLift, CDrag_induced and CM match the native solver to floating-point
  roundoff for both aircraft at Mach 0.30, 3 degrees angle of attack, and
  horizontal-tail dynamic-pressure ratio 0.92.
- The native and sectioned lattice coordinate/solver fields match to
  approximately machine precision. Patch-area differences remain below the
  0.5% relative tolerance.

The pinned RCAIDE fuseform generator has an area-accumulator defect: the
negative-side fuselage lifting-plane area is doubled because its accumulator
is not reset between the positive and negative symmetry passes. The project
adapter retains the correct per-side area; the validation report separately
corrects this known native metadata defect for area comparison rather than
copying it. The pinned generator also appends extra symmetric_wings metadata
for the fuselage; that auxiliary array is not read by the VLM solve and is
therefore reported separately from the solver-field contract.

The BWB's offset vertical-tail origin is mirrored together with its local
coordinates, matching RCAIDE's xz-symmetry convention. This is required for
the two BWB vertical-tail sides to occupy opposite lateral positions.

## Validation boundary

These tests establish native VLM lattice and coefficient parity for the
pinned reference vehicles. They do not establish whole-aircraft trim,
propulsion-wake coupling, viscous/profile drag, structural validity, mission
performance, or full-thickness fuselage/BWB OML continuity. The 737 fuselage
is represented by RCAIDE's simplified lifting plane; the BWB centerbody is
part of its blended-wing component. Neither is a full solid-body mesh.

JAX finite-difference gradient checks now cover both the fixed-topology
737/BWB common-core morph with C0/C1 seam treatment and within-layout
whole-vehicle shape morphs for the complete 737 and BWB VLM inventories.
The whole-vehicle tests include all tails and the 737 simplified fuselage
lifting plane. Cross-layout transition of the differing appendage topologies,
trim, wake coupling and mission-level optimization remain separate gates.
