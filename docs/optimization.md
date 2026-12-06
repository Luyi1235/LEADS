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

## Important solver boundary

The native RCAIDE VLM solver is **not** called inside the JAX objective by
this interface. The sectioned VLM adapter produces solver-input lattice
fields that are differentiable with respect to geometry. That does not make
the downstream native RCAIDE solver differentiable. The callback must
currently be a JAX-compatible surrogate/objective or a differentiable solver
implemented separately. Native RCAIDE VLM remains the independent validation
path, as used by `scripts/validate_morphed_737_bwb_vlm.py`.

Do not interpret a successful JAX gradient test as validation of aerodynamic
derivatives from the native RCAIDE solver.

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

def differentiable_aero_objective(vlm, design):
    # Illustrative differentiable lattice surrogate only.
    # Replace with a validated differentiable aerodynamic model.
    del design
    return (
        (jnp.mean(vlm.XC) - target_x) ** 2
        + 0.2 * (jnp.mean(vlm.ZC) - target_z) ** 2
    )

problem = MorphOptimizationProblem(
    aircraft_737,
    aircraft_bwb,
    differentiable_aero_objective,
    seams=seams,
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

The example objective is deliberately a lattice-field surrogate. It is not a
replacement for lift/drag calculations and should not be used to make aircraft
performance claims.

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
