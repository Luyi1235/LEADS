# Control-authority-aware cross-layout trim allocation

## Motivation

The current 737-to-BWB trim bridge maps the 737 horizontal-tail elevator to
several BWB pitch-capable surfaces. Driving the BWB elevator, flap and aileron
with one equal command creates a single control mode, but its trim Jacobian can
be poorly conditioned. A mathematically converged JAX root is not useful if
the available surface mix cannot independently control lift and pitching
moment within the allowed deflection range.

## Allocation rule

At the BWB endpoint, measure the scaled longitudinal trim residual
sensitivities using the native RCAIDE VLM:

- f = [dR_lift/dalpha, dR_moment/dalpha]
- E[:, i] = [dR_lift/ddelta_i, dR_moment/ddelta_i]

For a unit-norm actuator mix w, the trim Jacobian is [f, E w]. The allocator
first forms the actuator-space constraint c = E.T @ f and computes a basis N
for its nullspace. It then chooses the leading right singular vector of E N
and maps it back to actuator space, w = N v_max. Thus f.T @ E w = 0 and the
control response has maximum magnitude among unit-norm mixes satisfying that
orthogonality constraint. The two trim-Jacobian columns are orthogonal, which
improves local conditioning. The requested pitching-moment sign is taken from
the source-layout elevator so that the control command retains its meaning
through the morph. The weights are applied to physical target surface
deflections; they are not geometric scaling factors.

## Validation

The native stability-referenced trim script now:

1. Builds independent 1-degree perturbation bases for the BWB elevator, flap
   and aileron (the latter two are represented as symmetric elevons).
2. Measures each surface's lift/moment effectiveness through the activation-
   aware pinned RCAIDE VLM.
3. Computes the maximum-independence actuator mix.
4. Rebuilds one smooth source-elevator to target-multi-surface mode using those
   weights, preserving the existing two-equation implicit trim interface.
5. Reports the allocation weights, effectiveness, determinant and condition
   number before checking endpoint/midpoint trim and the JAX gradient.

The allocation is a local linearization at the BWB endpoint and zero control
command. It does not establish nonlinear trim feasibility, structural limits,
actuator scheduling or flight-envelope suitability. Native trim convergence
and bounded-control checks remain mandatory.
