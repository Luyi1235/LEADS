# Matched-lift cross-layout design search

## Purpose

The fixed-incidence CL/CDi optimizer is a differentiability demonstration.
It does not compare layouts under a common lift requirement. The new
native VLM search uses a common Mach 0.30 and velocity 102 m/s, with a
prescribed lift area L/q = CL*S (default 70 m2). Its aerodynamic objective
is induced drag area D_i/q = CDi*S. At a common density and velocity
these are equivalent to equal lift and minimum dimensional induced drag.
The density itself is not modeled in VLM; no aircraft weight is implied.

## Variables and constraints

- Layout fraction in [0,1] and symmetric outer-wing tip twist in degrees.
- A distributed seam fairing with default local parameter width 0.35.
- Twist is applied about each section quarter chord, about global Y, with
  a smooth quintic spanwise ramp and an endpoint-vanishing quartic morph
  envelope. The first three span stations remain unchanged, preserving
  the sampled seam derivative. The specified twist is a design amplitude,
  not the effective tip angle at every morph fraction.
- Geometry quality, C0, within-patch and cross-patch intersections must
  pass before VLM. The default maximum tangent-plane angle (10 degrees)
  and point displacement (1 m) are exploratory limits, not certified
  tolerances. The symmetry seam is topology-only.
- A bracketed incidence solve on [-2,10] degrees matches lift area within
  0.001 m2. The bounds are not a stall model. Infeasible candidates remain
  in the report; nonfinite solver results are errors, not valid designs.
- All combinations in the supplied discrete grid are evaluated. Endpoint
  twist duplicates are removed. The best feasible design and best
  zero-twist design are reported, followed by a rebuild/re-solve of the
  selected candidate. This is a sampled search, not a global optimum.

## Latest native smoke result

The pinned RCAIDE workflow evaluated 11 candidates on the reduced 216-panel
mesh and found all 11 feasible under the exploratory screens. The selected
candidate was alpha = 0.75 with a 2-degree tip-twist design (1.125-degree
effective twist), 2.619-degree matched-lift incidence, 0.2664 m maximum point
displacement, and 2.11-degree maximum tangent-plane angle. Its induced-drag
area was 0.95864 m2. The best zero-twist candidate was alpha = 1.0 with
0.97458 m2 induced-drag area. The selected twist therefore reduced the
sampled best zero-twist value by about 1.63%.

The target lift-area error for the selected candidate was approximately
7.2e-8 m2, well inside the 0.001 m2 tolerance. This is a reduced-grid
sensitivity result, not a global or whole-aircraft optimum.

## Reproduce

```bash
git submodule update --init --recursive
python -m pip install -e upstream/RCAIDE_LEADS
python -m pip install -e ".[test,jax]"
python scripts/validate_matched_lift_optimization.py
```

The CI smoke run uses a reduced mesh and a wider fairing band:
```bash
python scripts/validate_matched_lift_optimization.py --n-centerbody 8 --n-outer-wing 12 --n-curve 7 --fairing-width 0.45
```

Compare the zero-twist and selected designs at matching lift, checking
reported lift error, geometry constraints, and sensitivity to mesh
resolution. Native solver coefficients still exclude the 737 fuselage
lifting plane, tails, propulsion, viscous drag, trim and mission effects.
A positive pitching moment is reported, not balanced by a trim solve.
The host-side search does not claim automatic differentiation through the
bracketing or collision checks; the geometry twist kernel is JAX compatible.

## Next steps

Validate grid refinement and local continuous search, then introduce
trim degrees of freedom, mass and mission constraints, and full-thickness
OML geometry. Do not interpret the current sampled minimum as an optimal
whole-aircraft layout.
