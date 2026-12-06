# Differentiable cross-layout optimization interface

The optimization layer connects the current fixed-topology geometry pipeline to
a user-supplied differentiable scalar objective:

1. interpolate the corresponding 737/BWB patches with a bounded morph
   fraction, alpha;
2. optionally add low-order shape modes to the morphed point arrays;
3. optionally enforce positional C0 seams or apply the minimum-displacement
   discrete C1 projection;
4. build the fixed-topology RCAIDE VLM distribution fields;
5. combine the caller's scalar objective with seam, projection-displacement,
   and shape-regularization terms;
6. differentiate and minimize the scalar objective with JAX and bounded Adam.

## Native RCAIDE VLM differentiation

The pinned RCAIDE VLM implementation includes an explicit JAX path for
subsonic lattice coordinates and solves the aerodynamic influence system with
the active array namespace. The native solver can therefore be used inside
the JAX objective through `NativeRCAIDEVLMObjective` from
`cross_layout_morphing.adapters`.

The integration check
`scripts/validate_native_vlm_jax_gradient.py` differentiates the native
RCAIDE VLM with respect to the 737-to-BWB morph fraction and compares the
gradients of CLift, induced drag, and pitching moment with central finite
differences. On the pinned RCAIDE commit
`32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469`, the current 80-panel test
passed with relative gradient errors of approximately 1.2e-6 for CLift,
1.5e-6 for induced drag, and 2.6e-7 for CM.

The same finite-difference check also passes with the minimum-displacement
C1 projection active and the 737/BWB transverse scales evaluated dynamically
from alpha. The relative errors remain approximately 1.2e-6 for CLift,
1.5e-6 for induced drag, and 2.6e-7 for CM. The scalar objective path through
MorphOptimizationProblem and NativeRCAIDEVLMObjective also matches central
finite differences at approximately 1.2e-6 relative error.

The validated scope is still specific: subsonic Mach, explicit fixed-topology
lifting patches, the current sectioned VLM adapter, and the declared C0/C1
seam treatment. The pinned supersonic induced-velocity path is NumPy-only.
Rotor-wake coupling, whole-aircraft fuselage/tail lifting surfaces, trim,
viscous/profile drag, and Mission coupling are not covered by this gradient
test.

Use the native solver for the aerodynamic scalar callback when the conditions
and model scope match. Continue to validate every new gradient path against
finite differences and compare optimized candidates with independent native
RCAIDE analyses.

## Design vector

The design vector is

`[alpha, c_0, ..., c_(n_modes-1)]`

- alpha is the cross-layout interpolation fraction and is bounded to [0, 1]
  unless the caller supplies narrower bounds.
- Each coefficient c_i scales one supplied displacement mode. Mode arrays
  are specified in metres per unit coefficient, one array per patch, with
  shape `(n_modes, n_span, n_curve, 3)`.
- The same mode index must be present on every patch. Supply zero arrays for
  patches unaffected by a mode.

## Objective terms

The problem returns these components:

| Component | Meaning |
|---|---|
| aerodynamic | User-supplied differentiable scalar callback |
| c0_seam | Nondimensional positional seam residual |
| c1_seam | Nondimensional inward-derivative residual on required C1 seams |
| projection | Nondimensional displacement introduced by C0/C1 projection |
| shape_regularization | Weighted mean-square shape-mode coefficient |
| total | Weighted sum minimized by Adam |

The objective weights are non-negative. Set `enforce_c0=False` to retain
open seams and use a soft C0 penalty. Set `project_c1=True` to apply the
discrete C1 projection; this also closes declared positional seams. When C1
projection is enabled, the projection-displacement term is useful for
discouraging excessive local geometry changes.

## Minimal example

```python
import jax.numpy as jnp

from cross_layout_morphing import MorphOptimizationProblem
from cross_layout_morphing.adapters import make_native_rcaide_vlm_objective
from cross_layout_morphing.reference_cases import build_737_bwb_seam_scales

native_aero_objective = make_native_rcaide_vlm_objective(
    patch_ids=aircraft_737.patch_ids,
    center_of_gravity_a=cg_737,
    center_of_gravity_b=cg_bwb,
    conditions=conditions,
    settings=settings,
    scalarizer=lambda results, design: (
        results.CDrag_induced[0, 0] - 0.02 * results.CLift[0, 0]
    ),
)

problem = MorphOptimizationProblem(
    aircraft_737,
    aircraft_bwb,
    native_aero_objective,
    seams=seams,
    seam_scale_provider=lambda alpha, xp: build_737_bwb_seam_scales(
        reference_pair_metadata, alpha, xp=xp
    ),
    shape_modes=shape_modes,
    alpha_bounds=(0.0, 1.0),
    coefficient_bounds=(-0.25, 0.25),
    length_scale=aircraft_reference_length,
    enforce_c0=True,
    project_c1=True,
    projection_penalty_weight=10.0,
    shape_regularization_weight=0.01,
)

result = problem.minimize(
    max_iterations=300,
    learning_rate=0.02,
)

print(result.design)
print(result.components)
```

The example scalarizer calls the pinned native subsonic RCAIDE VLM solver.
Its physical scope is still limited by the supplied lifting surfaces,
conditions, and solver settings; it is not a whole-aircraft Mission analysis.

## Validation protocol

- Test objective gradients against central finite differences.
- Check design bounds and objective-component bookkeeping.
- Evaluate the optimized geometry with NumPy quality, seam, and intersection
  diagnostics outside the JAX trace.
- Re-run the candidate through the pinned native RCAIDE VLM solver and compare
  it with independently validated endpoint and intermediate reference cases.
- Only after this should the design be connected to a full-aircraft model,
  trim constraints, mission analysis, or a higher-level optimizer.

The present geometry and intersection screens operate on VLM camber surfaces.
They do not certify full-thickness OML continuity, watertightness, structural
integrity, or whole-aircraft collision freedom.
