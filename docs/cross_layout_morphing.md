# Cross-layout morphing: geometry foundation

## Scope of this increment

This increment establishes a project-owned, section-based representation and a
RCAIDE wing adapter. It does **not** modify the pinned RCAIDE source. The
implementation covers planform section properties and is intentionally smaller
than a complete aircraft morphing system.

Implemented section fields:

- normalized span station `eta` in `[0, 1]`;
- leading-edge coordinates `x_LE` and `z_LE` (the latter is the vertical
  displacement for a horizontal wing, or the cross-plane displacement for a
  vertical surface);
- chord, twist (radians), and thickness-to-chord ratio;
- projected span, origin, symmetry, and orientation metadata.

Airfoil shape, control surfaces, fuselage geometry, propulsion installation,
structural sizing, and Mission coupling are not yet morphed. The RCAIDE adapter
can retain a fixed per-section airfoil assignment, but it does not interpolate
airfoil coordinates. When no airfoils are supplied, the adapter creates
zero-camber sections (RCAIDE's flat-plate fallback).

## Fixed-topology pipeline

1. Read each source layout into `WingLayout`.
2. Validate each source layout (finite values, ordered span stations, positive
   chord/span, and non-negative thickness ratio).
3. Resample every source onto the same canonical `eta` grid with
   `canonicalize_layout`.
4. Blend the section arrays with `morph_layouts`. The output shape is
   independent of morph weight; the weight can be a JAX scalar.
5. Convert the canonical layout to an RCAIDE `Main_Wing` with
   `to_rcaide_wing`, or update an existing same-topology wing with
   `update_rcaide_wing`.
6. Pass that wing into the existing RCAIDE VLM workflow.

The canonical section count is a topology choice. It must remain unchanged for
all layouts in a compiled family. RCAIDE's `wing_lattice_layout` records the
segment associated with each lattice station, while
`Compiled_Lattice_Cases` captures a fixed layout and differentiates the numeric
wing inputs. Rebuilding the wing with a different number of sections invalidates
that compiled structure and is rejected by the adapter.

## Minimal example

```python
from cross_layout_morphing import (
    canonicalize_layout,
    make_layout,
    morph_layouts,
    to_rcaide_wing,
)

baseline = make_layout(
    eta=[0.0, 0.5, 1.0],
    leading_edge_x=[0.0, 0.6, 1.8],
    chord=[5.2, 3.0, 1.1],
    leading_edge_z=[0.0, 0.05, 0.15],
    twist=[0.02, 0.0, -0.04],
    thickness_to_chord=[0.14, 0.12, 0.10],
    span=30.0,
    symmetric=True,
)

blended = make_layout(
    eta=[0.0, 0.25, 0.75, 1.0],
    leading_edge_x=[0.0, 0.7, 2.2, 3.1],
    chord=[6.0, 4.2, 1.8, 0.8],
    leading_edge_z=[0.0, 0.02, 0.12, 0.20],
    twist=[0.04, 0.02, -0.03, -0.06],
    thickness_to_chord=[0.15, 0.14, 0.11, 0.09],
    span=32.0,
    symmetric=True,
)

baseline = canonicalize_layout(baseline, n_sections=9)
blended = canonicalize_layout(blended, n_sections=9)
intermediate = morph_layouts(baseline, blended, weight=0.35)
wing = to_rcaide_wing(intermediate, tag="morphed_main_wing")
```

Install the optional differentiable backend with `pip install -e '.[ad]'`.
The `morph_layouts` function itself can be used under `jax.jit`, `jax.grad`, or
`jax.jacfwd`; canonicalization is an eager preprocessing step.

## RCAIDE interface notes

The adapter writes the same geometric inputs read by RCAIDE's VLM wing lattice
builder: projected span, root chord, segment chord ratios, twist, leading-edge
sweep, dihedral, segment span stations/origins, and wing origin. It also fills
basic planform reference quantities (area, aspect ratio, MAC, taper, and
sweeps). For a compiled family, create one wing with the chosen section count
and update only its numeric fields; do not add/remove segments or change the
symmetry/orientation flags between evaluations.

The adapter is an integration seam, not an aerodynamic validation result. The
next validation increment should compare its generated lattice against an
explicit RCAIDE reference wing, then compare VLM outputs and JAX derivatives
against central finite differences.

## Validation

Run the NumPy and optional JAX tests with:

```bash
pip install -e '.[test,ad]'
pytest -q
```

The tests in this increment cover canonicalization, endpoint preservation,
intermediate geometry, shape invariance, geometric guards, adapter field
mapping through lightweight test doubles, and a JAX gradient against central
finite differences. They do not yet execute the actual RCAIDE VLM because that
requires the pinned upstream submodule and its full dependency stack. See
`docs/development_log.md` for the tested environment and current limitations.
