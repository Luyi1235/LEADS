# Differentiable aircraft trim

The project now provides a small, generic implicit trim solver in
`cross_layout_morphing.trim.solve_trim`. It solves a square system of
force/moment residuals for a vector of trim controls and uses JAX
`lax.custom_root` so gradients are taken through the converged equilibrium,
rather than through a fixed number of Newton iterations.

## API

```python
import jax.numpy as jnp
from cross_layout_morphing import solve_trim

def equilibrium(controls, morph_fraction, model_parameters):
    alpha, elevator = controls
    lift_residual = model_parameters.lift(alpha, elevator, morph_fraction)
    moment_residual = model_parameters.moment(alpha, elevator, morph_fraction)
    return jnp.stack((lift_residual, moment_residual))

trim = solve_trim(
    equilibrium,
    initial_controls=jnp.asarray([0.04, 0.0]),
    morph_fraction,
    model_parameters,
)
```

The residual vector must have the same length as the control vector. Typical
unknowns are angle of attack and elevator/elevon deflection; typical residuals
are normalized lift/weight balance and pitching-moment balance. Residuals
should be nondimensionalized or scaled so their magnitudes are comparable.

The result contains the converged controls, residual vector, infinity norm
and a boolean convergence flag. The result remains in JAX arrays and can be
used inside a larger differentiable objective.

## Numerical method and limitations

- Newton iterations use an exact JAX Jacobian with diagonal regularization.
- Each update is capped by a configurable Euclidean step norm.
- The implicit derivative solves the linearized trim equations at the root.
- A singular or poorly conditioned control-effectiveness matrix may fail to
  converge; callers must check `result.converged`.
- The generic solve_trim function does not impose physical bounds. NativeVLMTrimProblem now wraps its unknowns in a smooth tanh parameterization, enforcing declared flight-alpha and control-mode bounds without clipping the implicit root.
- NativeVLMTrimProblem supports one implicit control mode plus additional outer-design shape modes; these are passed separately so the trim solver never overwrites geometry-design coefficients.
- This remains a subsonic VLM trim model, not a full mission or propulsion trim analysis.

## Validation

The unit tests verify a two-control force/moment system against its analytic
solution and compare the implicit derivative of a morph-dependent trimmed
objective against central finite differences. A deliberately unreachable
residual system also verifies that non-convergence is reported.

## Next integration gate

The complete-vehicle native VLM and layout-specific control architectures are
now connected. The 737 horizontal-tail elevator is transported to the BWB
main-wing elevator/elevon mix using measured control effectiveness; no BWB
horizontal tail is fabricated. Endpoint and midpoint trims, bounded control
commands, and implicit induced-drag gradients are validated against native
RCAIDE and central finite differences.

The next gate is Mission integration: carry the converged geometry, CG,
control schedule and mass state into RCAIDE's sequential mission analyses,
then validate fuel burn, range, reserve/fuel margin and mission convergence
before treating mission outputs as optimization objectives or constraints.


## Native RCAIDE VLM integration

`NativeVLMTrimProblem` connects the implicit root solver to the complete
sectioned vehicle lattice and `NativeRCAIDEVLMObjective`. Its two controls
are flight angle of attack and one longitudinal control-mode coefficient;
its residuals are

```
CLift - W / (q_inf * S_ref) = 0
CM(CG) = 0
```

The target lift coefficient can also be supplied directly for prescribed-load
studies. The reference-case control mode maps the 737 horizontal-tail elevator
to the BWB main-wing elevator/elevon. The control coefficient is in radians
when using the RCAIDE-generated metre-per-radian basis.

Use `make_alpha_conditions_provider(Data, baseline_conditions)` when building
the native VLM objective. It inserts the flight angle from the final design
entry and creates fresh conditions for each evaluation. Static Mach, beta,
velocity and body rates remain NumPy arrays. The activation-aware VLM wrapper
uses a private function namespace to dispatch the solver's alpha sine/cosine
and related elementwise kernels through JAX, without modifying RCAIDE globals.

`NativeVLMTrimProblem.solve(morph_fraction, initial_controls)` returns the
implicit-root `TrimResult`; `evaluate_trimmed` also returns CLift, target CL,
CM and CDi. `trimmed_induced_drag` exposes CDi after trim and can be
differentiated with respect to the morph fraction through JAX custom_root.

The root solver does not impose control limits itself. Map unconstrained
controls through a smooth bounded parameterization (for example tanh) before
passing them to the residual. Validate convergence and control-limit margins
for every layout. This is a subsonic VLM trim model, not a full mission or
propulsion trim analysis.


## Trim-coupled layout and shape optimization

NativeVLMTrimProblem now reserves shape mode zero for the longitudinal
elevator/elevon command and permits additional shape modes as outer-design
parameters. The additional coefficients are passed with design_parameters;
they are not replaced by the implicit trim solve.

Flight alpha and the control-mode coefficient are bounded smoothly with a
tanh transform. The physical values returned in TrimResult.controls remain
inside the declared limits. Bounds default to the morph problem's flight-alpha
and first shape-mode bounds, and can be narrowed explicitly.

TrimmedMorphOptimizationProblem wraps this implicit trim solve in a bounded
outer optimizer. Its design vector is

    [layout_fraction, shape_mode_1, ..., shape_mode_n]

For every objective evaluation it:
1. builds the layout-dependent geometry with the selected outer shape modes;
2. solves lift/weight and pitching-moment equilibrium for flight alpha and
   the control-mode coefficient;
3. evaluates native VLM induced drag at the converged trim state;
4. adds optional control-effort and normalized shape-mode regularization;
5. adds an explicit failure penalty if the inner trim does not converge.

The optimizer returns both outer design variables and the physical trim
controls, along with separate outer-optimizer and trim convergence flags.
The implicit root derivative propagates sensitivities through the trim solve
to layout and additional shape parameters.

When extra design parameters are present, the native VLM design passed to
conditions/reference/CG providers is ordered as

    [layout_fraction, control_mode_coefficient, flight_alpha, shape_mode_1, ...]

Therefore use make_alpha_conditions_provider(..., design_index=2) rather
than relying on the final array entry. Reference-area and CG providers should
continue to use index zero for layout fraction.

This is a trim-constrained aerodynamic optimization layer, not yet a Mission
optimizer. Layout fraction is a continuation coordinate between the selected
reference geometries; it must not be interpreted as a free physical aircraft
design variable unless the corresponding geometry and systems design are
independently defined. Mission fuel burn, range and reserve constraints remain
the next integration gate.
