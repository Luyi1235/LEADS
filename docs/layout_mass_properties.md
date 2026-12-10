# Layout-dependent RCAIDE mass properties

## Purpose

The morphing geometry is not a structural model. This module does not estimate
mass from VLM panel area or camber-sheet coordinates. It imports component
masses, CGs and inertia tensors produced by native RCAIDE weight buildup at
each endpoint, then provides a topology-aware interpolation layer.

## Workflow

1. Build each endpoint RCAIDE Vehicle and initialize its native geometry.
2. Run its native weight buildup and component CG/MOI calculations.
3. Call extract_rcaide_mass_inventory. By default it automatically preserves
   RCAIDE Cabin, Cargo_Bay and Propellant components; pass exact paths to
   override that discovery.
4. Supply MassElementCorrespondence groups for components whose topology or
   names change. One-to-many and many-to-one groups are supported.
5. Call interpolate_layout_mass_properties for the desired layout fraction.
6. Pass the resulting LayoutMassProperties to build_vehicle_analyses.

Identical component paths are paired automatically. Unmapped mass-bearing
components cause an error by default. Lifecycle fade-in/fade-out is available
only through the explicit allow_unmapped_lifecycle=True opt-in.

## Physics conventions

Each mass element stores mass, global body-axis CG, and an inertia tensor
about its own CG in common vehicle body axes. Group aggregation and endpoint
interpolation use first moments and the parallel-axis theorem. Inertia
matrices are checked for symmetry, positive semidefiniteness and the principal
moment triangle inequality.

The installation adapter replaces selected original component masses and
installs equivalent inert RCAIDE Systems components. The native Mission
pre-process then includes those elements in its existing CG and inertia
recursions. Exact payload and fuel paths can be preserved so their mass
continues to change with native Mission fuel burn.

## Important limitations

- Component correspondence is engineering input, not inferred from geometric
  similarity. Split/merge groups are equivalent rigid-mass groupings, not
  structural load paths.
- The interpolation is a conceptual-design mass model. It does not predict
  structural sizing, aeroelasticity, stress, buckling, or certification loads.
- The native endpoint weight buildup must be run before inventory extraction.
- Preserve paths must be selected carefully. Preserving a cabin or propellant
  subtree excludes its entire mass from the interpolated OEW model.
- The installer disables the empirical OEW buildup for that analysis and
  requires a valid MTOW and takeoff dispatch mass. Native CG/MOI calculations
  remain enabled.
- This infrastructure is not yet connected to an approved 737/50%-transition/
  BWB component correspondence table. Existing mission cases therefore
  continue using their documented carrier Vehicle mass models.


## Native RCAIDE installation smoke test

The pinned-upstream integration workflow runs
`scripts/validate_layout_mass_properties.py`. It creates a minimal RCAIDE
component container, extracts its native mass inventory, installs a replacement
mass element, and verifies that RCAIDE's own center-of-gravity and inertia
recursions return the expected CG and tensor. This validates the adapter
boundary and mass-recursion contract; it is not a 737/BWB endpoint mass
correspondence validation.


## Endpoint inventory export

The native mission validation script accepts `--export-mass-inventories`.
It exports per-component path, class, mass, body-axis CG and inertia for the
737, current 50% transition carrier and BWB after native Mission setup. The
workflow stores this report in the `layout-mission-cases.json` artifact.
These inventories are the evidence base for preparing a reviewed component
correspondence table; they do not themselves establish that the 50% carrier
has BWB structural topology.


A separate GitHub Actions workflow runs the three layout missions in
mass-inventory-only mode. It skips the later control-allocation probes, enables
native component inertia calculations, and publishes a compact artifact with
the 737, 50% transition-carrier and BWB inventories plus native OEW mass/CG
parity deltas.

## Acceptance parity gate

Dynamic payload/fuel discovery follows the component class MRO, not only the
concrete class name. This is required for RCAIDE fuel definitions such as
Jet_A, which inherit from Propellant. Cabin, Cargo_Bay and Propellant
subclasses are preserved as native dynamic masses and excluded from the OEW
inventory.

The three-layout export gate now fails unless the extracted inventory
reproduces RCAIDE's native operating-empty mass, operating-empty CG and
operating-empty inertia tensor within explicit mass, CG and Frobenius-norm
inertia tolerances. The inertia tolerance is
max(1e-6 kg m^2, 1e-9 × the native tensor Frobenius norm). A green export without these parity checks is not sufficient
evidence of an OEW inventory.

