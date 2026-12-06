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
pitching moment, and CL/CDi against central finite differences. The optimizer
runs the linear and C1-constrained variants from the same initial morph
fraction and reports the optimized alpha, objective, gradient, solver status,
and reference quantities.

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
