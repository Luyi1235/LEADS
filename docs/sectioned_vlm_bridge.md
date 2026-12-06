# Sectioned multi-patch to RCAIDE VLM bridge

## Purpose

The bridge converts fixed-topology SectionedSurface patches into the panel,
horseshoe-vortex, collocation-point, normal, strip and indexing fields consumed
by the pinned RCAIDE VLM implementation. It allows the morphing kernel to
supply the dynamic point arrays while keeping panel counts and strip topology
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
- Both sides of a symmetric aircraft must be supplied as separate patches.
- Points are ordered root-to-tip along span and leading-edge-to-trailing-edge
  along each section curve.
- Patch IDs are deterministic and determine the concatenation order.
- The builder creates panel corners, quarter-chord bound-vortex endpoints,
  three-quarter-chord collocation endpoints, panel normals, strip chord,
  tangent incidence, chordwise/spanwise breaks and panel/surface IDs.
- Horizontal-tail and vertical-tail roles populate the corresponding
  RCAIDE strip metadata.
- Patch planform area is assembled as the sum of local strip chord times
  projected span increment. Vertical-tail roles use the Z span coordinate;
  other roles use the Y span coordinate.
- A patch with role=fuselage is rejected; full fuselage body paneling is not
  represented by this camber-surface adapter.
- No control-surface deflection or implicit symmetry expansion is applied.

## RCAIDE geometry object still required

VLM receives both VD and a geometry object. The geometry object supplies
reference_area, reference_chord, reference_span, mass_properties.center_of_gravity
and network metadata. The bridge does not infer these aircraft reference
quantities. They must be computed consistently for the current morphed layout;
reusing a conventional-aircraft reference area for a BWB endpoint can produce
misleading coefficients.

The current bridge is intended for clean, subsonic, fixed-topology VLM cases
without full fuselage body panels or wing-on-rotor coupling. Geometry-derived
lattice fields (including wing_areas) follow the supplied NumPy/JAX namespace;
discrete topology and strip metadata remain NumPy arrays because the pinned
RCAIDE solver uses NumPy indexing and repeat operations for those static fields.
The caller should supply a native RCAIDE
geometry object whose network configuration does not request rotor wake
coupling to geometry surfaces that differ from the supplied VD.

## Validation status

Synthetic tests check panel field shapes, strip indexing, surface IDs,
normals, projected patch areas and JAX gradients through the morphed lattice.
The next required gate is native parity: generate VD from a pinned RCAIDE wing
using its native generator and compare every common field against this
sectioned-surface builder at matching panel counts and geometry.

Passing the field-assembly tests does not establish aerodynamic coefficient
parity, full-aircraft VLM validity, fuselage/BWB OML quality, or optimizer
convergence.


## Native parity command

With the pinned RCAIDE submodule and its dependencies installed, compare the
sectioned lattice fields and strip topology against RCAIDE's native generator:

    python scripts/validate_sectioned_vlm_bridge.py --vehicle 737
    python scripts/validate_sectioned_vlm_bridge.py --vehicle bwb --n-spanwise 32

The command compares the common VLM lattice fields, strip breaks, panel
counts, and static leading/trailing-edge metadata. It is an integration
validation step and is not part of the lightweight CI suite.
