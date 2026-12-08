# Cross-layout section representation

## First implementation milestone

The first project-owned implementation introduces a fixed-topology section
field and a thin adapter from RCAIDE wing objects. The adapter imports upstream
helpers only when called, so the numerical kernel does not require RCAIDE at
import time.

## Canonical representation

SectionLayout stores a lifting surface on fixed normalized grids:

- eta: normalized span coordinate in [0, 1];
- xi: normalized chord coordinate in [0, 1];
- chord_ratio: local chord divided by root chord;
- leading_edge_x and leading_edge_z: offsets normalized by represented span;
- twist: local twist in radians;
- camber: dimensionless camber-line ordinate z/c on the (eta, xi) grid;
- span, root_chord and origin: dimensional reference quantities.

For an RCAIDE wing with XZ-plane symmetry, span is the semi-span because that
is the span passed to generate_wing_vortex_distribution. For a one-sided
non-symmetric wing it is the represented projected span. surface_mesh returns
a camber mesh with shape (n_eta, n_xi, 3) and uses RCAIDE's twist convention.

## Morphing contract

Two layouts must first be resampled onto exactly the same eta and xi grids.
blend_layouts(a, b, t) interpolates dimensional references and section fields
while leaving the grids unchanged. The number of sections, chordwise points,
and mesh connectivity therefore do not change with t.

geometry_validity returns array-valued checks suitable for JAX traces.
assert_geometry_valid is the host-side raising counterpart. Design bounds and
the extrapolation policy for t remain the caller's responsibility.

## RCAIDE integration findings

The pinned upstream source uses wing_lattice_layout to determine static
station, airfoil and control-surface structure. wing_lattice_inputs and
write_wing_lattice_inputs expose differentiable wing numbers. The
Compiled_Lattice_Cases class traces the lattice generator and its Jacobian,
then evaluates VLM with the generated lattice fields.

The next integration step is to feed canonical section fields into a
fixed-size RCAIDE lattice layout. Airfoil camber coordinates must become
explicit differentiable inputs (or a fixed-shape dynamic station field) if
cross-layout airfoil changes are to participate in JAX derivatives. Merely
changing the existing planform scalars leaves the upstream airfoil/layout
structure frozen.

## Current scope and limitations

- Clean horizontal wings with standard XZ-plane symmetry or a one-sided
  non-symmetric span representation are supported by the adapter.
- Moving control surfaces, vertical tails, fuselages and multi-surface vehicle
  morphing are not represented in this first milestone.
- This milestone validates geometry representation and interpolation only. It
  does not claim VLM, mission or optimization validity.
- Upstream RCAIDE is pinned to commit 32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469;
  do not silently advance it.


## Dynamic RCAIDE vortex-lattice injection

`section_mesh_fields` constructs panel corners, quarter-chord bound-vortex
points, three-quarter-chord control points, strip chord widths and spanwise
widths directly from the canonical SectionLayout. Its flattening and side
ordering match the pinned upstream `generate_wing_vortex_distribution`
implementation: positive-y side first, mirrored negative-y side second, with
the mirror taken about the aircraft XZ plane at global y = 0 (including the
wing-origin offset).

`inject_section_layouts_into_vortex_distribution` accepts an assembled
RCAIDE vortex distribution and a mapping from wing tags to SectionLayout
objects. It locates each wing's panel, strip and node slices from the static
`n_sw`/`n_cw` metadata, replaces only geometry fields, calls upstream
`postprocess_vortex_distribution` on a one-case lattice, then broadcasts the
recomputed fields to the original number of flow cases. Panel counts, leading
and trailing edge flags, chordwise breaks, spanwise breaks, surface IDs and
other topology metadata are preserved.

`generate_vortex_distribution_from_sections` wraps the standard RCAIDE
generator and applies one or more section layouts. For JAX traces, provide
static NumPy `wing_lattice_layout` objects through the `layouts` argument;
the SectionLayout numeric fields can be JAX values.

The current VLM force reconstruction assumes uniform chordwise panel
fractions, so `xi` must be uniformly spaced. Spanwise `eta` may be
nonuniform. Run `validate_section_layout_for_vlm` before tracing to validate
the static grid and host-side geometry validity. Inside a trace, use
`geometry_validity` to form differentiable or constraint checks. Control surfaces and vertical lifting surfaces are not yet
supported by the section injector.

The injector updates the vortex distribution's per-side planform areas. It
does not silently overwrite vehicle reference area/chord/span: callers must
set the vehicle reference quantities consistently with the morphed geometry
before comparing non-dimensional VLM coefficients.


## JAX-facing VLM field tuple

`section_lattice_fields` returns the updated lattice fields in the exact
`VLM.LATTICE_FIELDS` order used by RCAIDE's `Compiled_Lattice_Cases.evaluate`.
This avoids returning an RCAIDE `Data` object from a JAX-compiled function:
the Data container is built internally during tracing, while the function's
output is a tuple of array leaves. A typical integration captures a static
base vortex distribution, geometry and settings in a closure and passes
SectionLayout values as the dynamic JAX argument.


### Minimal integration pattern

Build the base RCAIDE lattice once so its topology and metadata stay static.
Then compile only the section-driven fields:

```python
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method import (
    generate_vortex_distribution,
)
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM import (
    LATTICE_FIELDS, VLM,
)
from RCAIDE.Framework.Core import Data
from cross_layout_morphing import section_lattice_fields, section_reference_values
import jax

base_vd = generate_vortex_distribution(conditions, settings, vehicle, layouts)

def lattice_fields(layout):
    return section_lattice_fields(
        base_vd, vehicle, {"main_wing": layout}, settings
    )

compiled_lattice_fields = jax.jit(lattice_fields)
fields = compiled_lattice_fields(morphed_layout)

vd = Data()
for key in base_vd.keys():
    vd[key] = base_vd[key]
for key, value in zip(LATTICE_FIELDS, fields):
    vd[key] = value

results = VLM(conditions, settings, vehicle, VD=vd)
```

For a single symmetric reference wing, update the VLM normalization before
solving:

```python
reference = section_reference_values(morphed_layout, symmetric=True)
vehicle.reference_area = reference["reference_area"]
vehicle.reference_span = reference["reference_span"]
vehicle.reference_chord = reference["reference_chord"]
vehicle.wings.main_wing.areas.reference = reference["reference_area"]
```

Before comparing coefficients across layouts, update the vehicle's reference
area, span, chord and the target wing's `areas.reference` using
`section_reference_values`. For a multi-wing vehicle, preserve the chosen
aircraft reference convention rather than blindly replacing the global
reference area with every morphing surface's area.


## Full VLM endpoint verification

The integration test tests/test_vlm_integration.py loads the pinned upstream
wing lattice generator, postprocessor, influence-coefficient solver, RHS
builder and VLM implementation. It creates a clean synthetic RCAIDE wing
fixture and uses the actual upstream wing mesher to build both endpoint
lattices. Only unused RCAIDE package glue (airfoil file I/O, rotor wake and
fuselage collocation imports) is stubbed; the geometry meshing, aerodynamic
post-processing and solve are the upstream implementations.

For two layouts on the same static grid, the test checks that the section
lattice at morph fractions 0 and 1 reproduces the corresponding endpoint
lattice, and that full VLM outputs (lift, induced drag, pitching moment,
panel pressure and circulation) agree with direct endpoint solves. It also
checks that an intermediate geometry produces finite aerodynamic results.
A multi-case test also repeats one injected geometry across a three-point
angle-of-attack sweep at fixed Mach and checks finite, increasing lift.
A second integration test differentiates the full pinned VLM lift solution
through the section injector with JAX and compares its gradient against a
central finite difference. Both endpoint and derivative tests now start from
a vortex distribution generated by the pinned upstream wing mesher, rather
than a test-only lattice assembled from the new section mesh builder. The VLM endpoint and derivative tests use the
actual upstream aerodynamic solve; they are not a replacement for validation
against wind-tunnel data or a full aircraft mission.


## RCAIDE analysis and Mission hook

The project-owned module rcaide_mission.py provides
attach_section_layouts_to_vlm_analysis(analysis, section_layouts). Attach it
before Mission initialization/evaluation:

```python
from cross_layout_morphing import attach_section_layouts_to_vlm_analysis

vlm_analysis.settings.use_surrogate = False
attach_section_layouts_to_vlm_analysis(
    vlm_analysis,
    {"main_wing": morphed_layout},
)
# Add vlm_analysis to the Mission analysis stack as usual.
# Its initialize method captures the static base lattice and installs the
# section-aware inviscid-wing evaluator before segment evaluation.
```

The hook delegates to RCAIDE's existing evaluate_no_surrogate routine. A
ContextVar-backed dispatcher intercepts every VLM call made by that routine,
injects the section lattice, repeats it to match the current flight-case count,
and then calls the original upstream VLM. This preserves RCAIDE's normal
equilibrium and stability-derivative perturbation logic instead of
reimplementing it. Target-wing reference areas are updated; aircraft-level
reference area, span and chord remain caller-managed.

Limitations: use_surrogate must be False; target wings must be horizontal and
have no moving control surfaces; the SectionLayout grid must match the static
base lattice panel counts. The hook is now exercised inside both kinematic and
powered Sequential_Segments climb/cruise missions with the pinned RCAIDE VLM;
see the end-to-end validation below.


## End-to-end Sequential_Segments smoke test

The full-RCAIDE integration module tests/test_mission_integration.py installs
the pinned RCAIDE submodule and runs two real two-phase Sequential_Segments
missions, each with a constant-rate climb followed by constant-speed,
constant-altitude cruise. Both use RCAIDE's actual preprocessing, state
initialization, mission solver, aerodynamic analysis and post-processing.
The section-morphed VLM dispatcher is instrumented at its persistent upstream
VLM target to verify that every Mission VLM solve receives the injected,
case-broadcast vortex distribution.

The kinematic fixture solves vertical force balance through pitch angle. The
powered fixture adds a sized 3000 N RCAIDE Turbofan, Jet-A fuel, a Fuel_Line and
a Non_Integral_Tank. It activates longitudinal and vertical force residuals
and solves them with throttle and pitch angle in both phases. The test checks
Mission convergence, finite positive thrust and fuel flow, tank fuel depletion,
and longitudinal/vertical residual magnitudes below 1e-4.

The powered fixture also validates RCAIDE's compiled Mission Jacobian:
compiled and finite-difference climb/cruise solutions are compared, including
final tank fuel mass. A directional derivative of the outboard section twist
is traced through the VLM solve and powered-cruise force residual, then checked
against a central finite difference of the same residual input path.

Scope: this validates one small turbofan-powered climb/cruise fixture and a
section-layout derivative of its force residual, not a calibrated aircraft
performance model or a total derivative of mission fuel burn. Full
six-degree-of-freedom moment trim, control-surface design variables, propulsion
sizing trade studies and an outer mission optimizer remain future work.
