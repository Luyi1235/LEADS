# Cross-layout morph optimization

## Current proof of concept

The project now contains a scalar optimizer that connects:

1. The 737/BWB fixed-topology reference pair.
2. Linear or C1-constrained morph geometry.
3. The sectioned-to-RCAIDE VLM distribution adapter.
4. The pinned RCAIDE native VLM solver.
5. JAX automatic differentiation.
6. SciPy L-BFGS-B with the morph fraction bounded to [0, 1].

The public entry point is:

    maximize_morph_lift_to_induced_drag(...)

The current design variable is only the layout morph fraction alpha. The
objective is to maximize CLift / CDrag_induced at a fixed angle of attack and
Mach number. The optimizer can evaluate either the raw linear morph or the
C1-constrained candidate.

A separate sampled matched-lift/tip-twist search is also available through
matched_lift.py and validate_matched_lift_optimization.py. It varies the
layout fraction and symmetric outer-wing tip-twist design, solves angle of
attack to match a target lift area, and screens candidates using G1
tangent-plane angle, maximum geometric displacement, and lift residual. It
rebuilds and re-solves the selected candidate rather than trusting only the
coarse search record.

The seam metadata is built once for the optimization call, with transverse
scales interpolated at alpha = 0.5. These are fixed parameterization scales
during the gradient-based solve; they are not recomputed from a traced alpha.

## Reproduce

With the pinned RCAIDE submodule initialized and project extras installed:

    git submodule update --init --recursive
    python -m pip install -e upstream/RCAIDE_LEADS
    python -m pip install -e ".[test,jax]"
    python scripts/validate_jax_cross_layout_vlm_gradient.py
    python scripts/optimize_737_bwb_morph_fraction.py

The gradient validation compares JAX derivatives of CLift, induced drag,
pitching moment, and CL/CDi against central finite differences. The scalar
optimizer runs the linear and C1-constrained variants from the same initial
morph fraction and reports the optimized alpha, objective, gradient, solver
status, and reference quantities. The matched-lift search reports all sampled
candidates, the best zero-twist baseline, and a reverified selected candidate.

## Latest proof-of-concept result

The native workflow completed the scalar optimization for both variants:
alpha = 0.84719 for the linear morph (CL/CDi = 66.154) and alpha = 0.84220 for
the C1-constrained morph (CL/CDi = 66.092), at fixed 3-degree angle of attack
and Mach 0.30.

The matched-lift/tip-twist search used a coarse 216-panel mesh, target lift
area 70 m2, Mach 0.30 and 102 m/s. All 11 sampled candidates were feasible.
The best candidate was alpha = 0.75 with a 2-degree tip-twist design
(1.125-degree effective twist), angle of attack 2.619 degrees, maximum
displacement 0.2664 m, maximum G1 tangent-plane angle 2.11 degrees, and
induced-drag area 0.95864 m2. The best zero-twist candidate had induced-drag
area 0.97458 m2, so the selected twist reduced that metric by about 1.63%.

The JAX/finite-difference gradient validation at alpha = 0.5 reported maximum
relative errors of 4.09e-10 (linear) and 6.31e-10 (C1-constrained).

## Interpretation and limitations

This is an integration proof, not yet a design recommendation. The current
objective includes induced drag only; it excludes profile/viscous drag,
compressibility corrections beyond the selected subsonic VLM model, trim,
stability constraints, structural constraints, propulsion, tails and omitted
aircraft components. Angle of attack is fixed rather than solved as a trim
variable. The current reference pair uses four VLM camber/lifting-plane
patches rather than a full-thickness outer-mold-line model.

The C1-projected candidate changes the local geometry. Its VLM coefficient
sensitivity is small in the current test case, but that does not certify its
physical validity. The C1 scales must be checked against full OML geometry,
and geometry, aerodynamic, structural, trim and mission constraints must be
added before this optimizer is used for aircraft design.

The next optimization milestones are:
- Promote alpha into a vector of interpretable planform and section design
  variables while preserving fixed topology.
- Add lift/trim constraints and total drag rather than induced drag alone.
- Include tails, body lift, propulsion and complete aircraft reference data.
- Couple the converged aerodynamic state to RCAIDE Mission analyses.
- Validate gradients and optimizer convergence across multiple layouts and
  mesh resolutions.
