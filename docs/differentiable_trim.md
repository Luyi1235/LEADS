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
- The solver does not silently clip control limits. Control bounds must be
  enforced by the caller or by a bounded trim parameterization.
- This is a generic equilibrium solver, not yet a coupled RCAIDE trim analysis.

## Validation

The unit tests verify a two-control force/moment system against its analytic
solution and compare the implicit derivative of a morph-dependent trimmed
objective against central finite differences. A deliberately unreachable
residual system also verifies that non-convergence is reported.

## Next integration gate

Connect the solver to the complete-vehicle native VLM using each layout's
actual control architecture: 737 elevator on the horizontal tail, and BWB
elevon/elevator control surfaces on the blended wing. The two configurations
must retain their own control-effectiveness maps; a nonexistent BWB horizontal
tail must not be fabricated to force identical topology. Then validate trim
residuals, control deflection limits, and implicit gradients against finite
differences before adding Mission constraints.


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
