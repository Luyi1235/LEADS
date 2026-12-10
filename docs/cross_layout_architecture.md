# Cross-layout morphing: first implementation slice

## Scope
This slice establishes a project-owned, fixed-size section representation. It does not modify pinned RCAIDE source and does not claim VLM, mission, or optimization integration.

## Data contract
SectionLayout stores a fixed ordered set of spanwise fields: normalized span coordinate, chord ratio, leading-edge sweep, dihedral, twist, camber, and thickness ratio. Span and root chord remain physical scalars. Each aircraft is sampled onto the same uniform n_sections grid before blending.

## Pipeline
1. Preprocess with NumPy: traverse RCAIDE wing segments and resample using canonicalize_wing. Object traversal and airfoil file access remain outside JIT.
2. Morph with NumPy or JAX: call blend_layouts(layout_a, layout_b, weight).
3. Evaluate reference geometry with evaluate_reference_surface; leading- and trailing-edge curves retain invariant shapes.
4. Run validate_layout before expensive aerodynamic analysis.

## Next milestones
- Sample segment airfoils onto a fixed chordwise grid and document treatment of different airfoil point distributions.
- Map canonical sections into RCAIDE wing_lattice_layout static station/control-surface metadata.
- Build a fixed-shape VLM lattice adapter and assert panel counts, surface IDs, and array shapes remain invariant.
- Compare baseline geometry against generate_wing_vortex_distribution.
- Add JAX JIT and jacfwd versus central finite-difference tests before claiming differentiable aerodynamic derivatives.

## Known limitations
- Camber is initialized to zero in this first slice.
- Control-surface geometry and mirrored-layout transformations are not represented.
- The reference-surface kernel is a simplified geometry parameterization, not a replacement for RCAIDE wing geometry or VLM mesh generation.
- Validation is host-side and must not run inside a JIT-compiled path.
