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

## Whole-vehicle VLM assembly

The sectioned VLM adapter and native objective now support the complete VLM
surface inventory of the pinned reference vehicles. At 24 spanwise by 8
chordwise panels per surface, the 737 wing, horizontal tail, vertical tail and
simplified fuselage lifting plane assemble to 1,344 panels; the BWB blended
wing and twin vertical tails assemble to 768 panels. Their native and
sectioned CLift, CDrag_induced and CM values match to floating-point roundoff
at the tested subsonic condition. See
`docs/whole_vehicle_vlm_validation.md` for the machine-checked results and
the pinned upstream fuseform area-metadata defect.

For a whole-aircraft objective, pass the source `AircraftGeometry` and the
native component ordering to the adapter. A reference-geometry provider is
important because the aircraft reference area is not the sum of wing, tail
and fuselage lifting-plane areas:

```python
from cross_layout_morphing.adapters import (
    make_native_rcaide_vlm_objective,
    rcaide_vehicle_vlm_patch_order,
)

patch_order = rcaide_vehicle_vlm_patch_order(vehicle_737)

def reference_geometry(design, xp, distribution):
    del distribution
    alpha = design[0]
    area = (1.0 - alpha) * S_ref_737 + alpha * S_ref_shape_target
    span = (1.0 - alpha) * b_ref_737 + alpha * b_ref_shape_target
    return area, span, area / span

native_objective = make_native_rcaide_vlm_objective(
    patch_ids=patch_order,
    aircraft_geometry=geometry_737,
    center_of_gravity_a=cg_737,
    center_of_gravity_b=cg_target,
    conditions=conditions,
    settings=settings,
    scalarizer=lambda results, design: results.CDrag_induced[0, 0],
    reference_geometry_provider=reference_geometry,
)

problem = MorphOptimizationProblem(
    geometry_737,
    geometry_737_shape_target,
    native_objective,
    patch_order=patch_order,
    enforce_c0=False,
)
```

The example uses two geometries with the same component topology (a
within-layout shape optimization). The `aircraft_geometry` argument lets the
native objective group positive/negative patches into physical wing
components and excludes the simplified fuselage lifting-plane patches from
`geometry.wings`. `patch_order` must be used consistently by both the
optimizer and the objective adapter.

**Gradient status:** full-vehicle JAX gradients through the native VLM
have now passed central finite-difference checks for both reference aircraft.
For the 737 (560 panels), relative errors are 1.08e-9 for CLift, 6.78e-9 for
induced drag, 5.82e-10 for CM, and 3.34e-8 for the combined optimization
objective. For the BWB (320 panels), the corresponding errors are
9.04e-11, 6.58e-10, 1.72e-11 and 2.78e-9. These are within-layout shape
perturbations; the fixed-topology common-core cross-layout morph with C0/C1
seam treatment has its own independent gradient validation.

## Topology boundary for cross-layout morphing

The native reference inventories are not topologically identical. The 737 has
a horizontal tail and one vertical tail; the BWB has no horizontal tail and
uses two offset vertical tails. The current fixed-topology morph therefore
optimizes the common wing/centerbody core and does not claim to morph these
appendages into one another. A separate component-transition representation
is required before all tails can participate in a single differentiable
cross-layout optimization.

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


## Alpha-dependent shape-mode providers

MorphOptimizationProblem also accepts shape_mode_provider(alpha, xp) together
with n_shape_modes. The provider returns one basis array per patch with shape
(n_modes, n_span, n_curve, 3). This supports control-surface modes whose
location changes between layouts, for example a 737 horizontal-tail elevator
mode transitioning into a BWB main-wing elevon mode. The returned basis is
interpolated in the same alpha coordinate as the aircraft geometry and remains
differentiable under JAX. Static shape_modes and a dynamic provider are
mutually exclusive.


## 737 elevator to BWB elevon control mode

The reference_cases control_surface_transition module can build a control-mode
basis directly from the pinned RCAIDE geometry importer. It perturbs the 737
horizontal-stabilizer elevator and BWB main-wing elevator by +/- a small angle,
imports both endpoint vehicles, and central-differences the resulting canonical
patch coordinates. The returned ControlSurfaceMorphBasis is callable as an
alpha-dependent shape_mode_provider and supplies metres-per-radian basis
arrays to MorphOptimizationProblem.

This is a local linearization around the current control deflections. It is
appropriate for small-angle gradient/trim development, not a replacement for
RCAIDE's exact finite-angle hinge kinematics at large deflections. Rebuild the
basis if the baseline control command, control-surface geometry or VLM grid
changes.


## Lift and pitch trim merit function

`make_trim_objective_scalarizer` builds a differentiable merit function for
the native RCAIDE VLM result:

    J_trim = w_L (CL - CL_target)^2
           + w_M (CM_cg - CM_target)^2
           + w_D CDi
           + w_u ||u||^2

The moment coefficient is the native VLM pitching moment about the
interpolated center of gravity supplied to the adapter. The optional control
indices select entries in the optimizer design vector (for example, the
elevator/elevon mode coefficient) for effort regularization.

This is a soft-constraint objective, not a simultaneous equation trim solver.
A production trim study must vary flight angle of attack and control
commands, report the unweighted CL and CM residuals, enforce operational
limits, and verify the solution with the independent native RCAIDE analysis.
The layout fraction remains design index 0; when enabled, flight alpha is a
separate radian-valued design variable at index 1.


## Independent flight angle of attack

For a direct bounded optimization that varies flight angle of attack together
with layout and shape, set `flight_alpha_bounds`. The optimizer design vector
then has the stable ordering:

    [layout_fraction, flight_alpha_rad, shape_mode_0, ..., shape_mode_n]

Without `flight_alpha_bounds`, the legacy ordering
`[layout_fraction, shape_mode_0, ...]` is unchanged. Flight angle is in
radians; it does not alter the geometry interpolation or the control-mode
basis interpolation, both of which continue to use `layout_fraction`.

For the native VLM adapter, construct fresh conditions from the flight-alpha
slot before creating the native objective:

```python
from cross_layout_morphing.adapters import (
    make_alpha_conditions_provider,
    make_native_rcaide_vlm_objective,
)

conditions_provider = make_alpha_conditions_provider(
    RCAIDEData,
    baseline_conditions,
    design_index=1,
)
native_aero_objective = make_native_rcaide_vlm_objective(
    patch_ids=aircraft_737.patch_ids,
    center_of_gravity_a=cg_737,
    center_of_gravity_b=cg_bwb,
    conditions=baseline_conditions,
    conditions_provider=conditions_provider,
    settings=settings,
    scalarizer=trim_scalarizer,
)

problem = MorphOptimizationProblem(
    aircraft_737,
    aircraft_bwb,
    native_aero_objective,
    shape_mode_provider=control_surface_basis,
    n_shape_modes=1,
    flight_alpha_bounds=(np.deg2rad(-2.0), np.deg2rad(14.0)),
    initial_flight_alpha=np.deg2rad(3.0),
    coefficient_bounds=(-np.deg2rad(25.0), np.deg2rad(25.0)),
)
assert problem.flight_alpha_index == 1
```

The adapter reads layout fraction from design index 0 for CG/reference
interpolation; the conditions provider reads the independent flight-alpha
index. Shape-mode coefficients begin at index 2 when flight alpha is enabled.
This avoids accidentally using the layout fraction as angle of attack.

`NativeVLMTrimProblem` remains the preferred route when solving the two
longitudinal equilibrium equations explicitly. Its implicit root solve owns
the [flight alpha, elevator/elevon command] unknowns and forwards the solved
flight alpha through the optional flight-alpha slot in `MorphOptimizationProblem`
so the shape-mode coefficient offset remains consistent. Do not optimize a
second flight-alpha variable in an outer objective while using this implicit
trim layer.


## Exact trim inside the outer design loop

For studies where lift and pitch equilibrium must be solved rather than
penalized, use NativeVLMTrimProblem with
TrimmedMorphOptimizationProblem. The first shape mode is reserved for the
implicit elevator/elevon control. Further modes are outer design variables.
The inner root solves flight alpha and the first mode coefficient at every
outer objective evaluation; the objective then uses induced drag from that
trimmed native VLM result.

This differs from make_trim_objective_scalarizer, which is a soft merit
function over a single untrimmed VLM evaluation. Use the exact-trim path when
reporting trimmed drag or when the design is subject to hard lift/pitch
equilibrium. Flight-alpha and control-mode limits are enforced through a
smooth tanh parameterization. Check both the optimizer's convergence flag
and the returned trim_converged flag.

See docs/differentiable_trim.md for the design-vector contract, additional
shape-mode handling, provider indices and limitations. This outer optimizer
does not yet evaluate a full RCAIDE Mission; Mission energy/fuel-burn
integration remains separate.
