# Native RCAIDE integration validation

## Why this gate is separate

The lightweight CI suite validates project-owned geometry, seam, VLM field
assembly, and JAX derivative behavior. It does not install or import the pinned
RCAIDE submodule. Passing those tests is not evidence of native RCAIDE parity.

The RCAIDE native integration GitHub Actions workflow checks out the pinned
upstream/RCAIDE_LEADS submodule and runs the integration scripts against the
actual 737 and BWB reference vehicles. It is triggered by relevant changes on
feature/** branches and can also be started manually from the Actions page.

## Checks performed

1. validate_rcaide_vlm_adapter.py --vehicle 737 and --vehicle bwb compare
   imported positive/negative wing camber-lattice nodes against the pinned
   native RCAIDE wing generator.
2. validate_rcaide_fuselage_adapter.py compares both sides of the imported
   737 simplified fuselage lifting-plane lattice against a separate call to
   the native RCAIDE fuseform generator.
3. validate_sectioned_vlm_bridge.py --vehicle 737 and --vehicle bwb
   initialize native wing planform data, then compare sectioned-builder VLM
   fields and static topology against native RCAIDE-generated distributions.
   Node and solver-input fields use strict tolerances; wing area uses a
   separately reported 0.5% default tolerance because the project integrates
   the sampled panel grid while RCAIDE uses the exact segmented planform.
4. prepare_737_bwb_morph_pair.py records the provisional patch inventory,
   endpoint seam gaps, endpoint projection corrections, intermediate seam
   penalties, patch-quality metrics, within-patch self-intersections, C1
   derivative mismatches, cross-patch intersections, and a separately reported
   C1 tangent-projected candidate with its displacement and geometry-quality
   checks. The script fails the native workflow if any sampled candidate has
   degenerate panels, open declared seams, within/cross-patch intersections;
   the C1-projected candidate must additionally pass C0/C1/G1 screening.
5. validate_morphed_737_bwb_vlm.py runs the native VLM solver on the raw
   linear morph, C1 tangent-projected candidate, and endpoint-preserving
   faired candidate at each requested fraction, reporting reference quantities
   and coefficients separately.
6. validate_jax_cross_layout_vlm_gradient.py differentiates the native VLM
   outputs through both geometry variants and compares JAX derivatives with
   central finite differences.
7. optimize_737_bwb_morph_fraction.py runs the scalar CL/CDi optimization with
   JAX gradients and SciPy L-BFGS-B for the linear and C1-constrained variants.
8. validate_matched_lift_optimization.py performs the sampled layout/tip-twist
   search with bracketed matched-lift solves, G1 screening, displacement
   constraints, and a selected-candidate re-verification.

The centerbody positive/negative half-patches share a root edge on the
aircraft symmetry plane. The reference-pair script declares this as an
explicit symmetry seam, so the cross-patch checker exempts only that shared
edge and continues to report any area overlap or intersection away from it.

The native auxiliary CS field is reported diagnostically but is not a gating
solver input: the pinned RCAIDE generator currently forms it with
(cs_ws[:1] + cs_ws[1:]) / 2, pairing each strip with the root chord instead of
adjacent stations. The project builder reports the adjacent-station strip
chord. CS is not in RCAIDE VLM.LATTICE_FIELDS and is not read by VLM; the
upstream source is left unchanged.

Machine-readable reports and the Python environment snapshot are uploaded as
the rcaide-native-validation workflow artifact, including when a validation
step fails.

## Latest observed validation run

The native integration workflow run #56 on 2026-12-06 (project commit
da69ffd893ea4c867c0417ef09b59462b38edfed) completed successfully against the
pinned RCAIDE submodule. All 17 workflow steps passed, including native
geometry parity, explicit morph-geometry regression gates, JAX gradients,
scalar optimization, and the matched-lift/twist search.

For the current 737/BWB four-patch camber-surface reference pair:

- Both centerbody-to-outer-wing endpoint seams have zero positional gap and
  zero midpoint-projection correction.
- The declared centerbody symmetry seam correctly exempts its legitimate
  half-wing root contact. No illegal cross-patch intersections were detected
  among the six patch pairs at any of the five sampled morph fractions.
- No non-adjacent panel self-intersections were reported within any of the
  four patches at those fractions, either before or after C0/C1 projection.
- The raw linear morph fails the parameterized C1 derivative screen at
  intermediate fractions. The C1 tangent projection reduces the derivative
  mismatch to numerical roundoff at all five samples while preserving C0.
- The largest point displacement caused by C1 projection increases from
  0.0028 m at alpha = 0 to 0.4729 m at alpha = 1.0. Projected meshes retain
  positive panel areas and have no detected within- or cross-patch
  intersections at the sampled fractions.
- Native RCAIDE VLM completed the raw linear morph and C1-projected candidate
  at all five fractions with 912 panels and finite coefficients. Maximum
  absolute coefficient changes were approximately 1.83e-4 in CLift,
  3.03e-6 in CDrag_induced, and 6.13e-4 in CM.
- JAX derivatives through the complete native VLM solver matched central
  finite differences at alpha = 0.5. Maximum relative errors were
  4.09e-10 for the linear morph and 6.31e-10 for the C1-constrained morph.
- The scalar L-BFGS-B optimization of CL/CDi converged in six iterations:
  alpha = 0.84719 for the linear morph (CL/CDi = 66.154) and alpha = 0.84220
  for the C1-constrained morph (CL/CDi = 66.092), at fixed alpha-of-attack
  3 degrees and Mach 0.30.
- The separate matched-lift/tip-twist search evaluated 11 candidates and
  found all 11 feasible under its stated G1, displacement, and lift-error
  screens. Its best sampled candidate was alpha = 0.75 with a 2-degree
  tip-twist design (1.125-degree effective twist), angle of attack
  2.619 degrees, maximum displacement 0.2664 m, maximum G1 tangent-plane
  angle 2.11 degrees, and induced-drag area 0.95864 m2. The best zero-twist
  candidate had induced-drag area 0.97458 m2, so the selected twist reduced
  this metric by about 1.63%.

The scalar L-BFGS-B result and the matched-lift/twist search are different
proofs of concept: the former maximizes CL/CDi at fixed angle of attack; the
latter uses a coarse 216-panel discretization and solves angle of attack to
match a target lift area of 70 m2 while sampling layout fraction and twist.
Both use induced drag only. These are not whole-aircraft design optima.

The results establish a working differentiable cross-layout VLM and
preliminary optimization loop, not a final aircraft design. The four-patch
camber-surface model omits full-thickness OML geometry and several aircraft
components. It does not establish viscous drag, trim/stability, structural
feasibility, propulsion matching, or mission-level performance.

## Run on a workstation

Clone with the pinned submodule and install the upstream package:

    git clone --recurse-submodules https://github.com/Luyi1235/LEADS.git
    cd LEADS
    python -m pip install -e upstream/RCAIDE_LEADS
    python -m pip install -e ".[test,jax]"

Run the integration gate in the same order as CI:

    python scripts/validate_rcaide_vlm_adapter.py --vehicle 737
    python scripts/validate_rcaide_vlm_adapter.py --vehicle bwb
    python scripts/validate_rcaide_fuselage_adapter.py
    python scripts/validate_sectioned_vlm_bridge.py --vehicle 737
    python scripts/validate_sectioned_vlm_bridge.py --vehicle bwb
    python scripts/prepare_737_bwb_morph_pair.py
    python scripts/validate_morphed_737_bwb_vlm.py
    python scripts/validate_jax_cross_layout_vlm_gradient.py
    python scripts/optimize_737_bwb_morph_fraction.py
    python scripts/validate_matched_lift_optimization.py

The native node checks should pass at the requested tolerances before field
parity is interpreted. A field-parity failure must be diagnosed by field and
topology report; do not loosen tolerances merely to obtain a green result.

## What this does not establish

These checks validate native lattice node and field assembly parity for the
tested reference discretizations. Cross-patch intersection checks cover only
the four declared VLM camber patches and their explicit seam topology; they do
not cover omitted tails, full-thickness OML skins, or all aircraft components.
The checks do not establish whole-aircraft aerodynamic coefficient parity,
physical 737-to-BWB OML continuity, watertightness, trim/stability feasibility,
structural feasibility, propulsion matching, or mission performance. The
current optimizers are preliminary induced-drag-only proof-of-concept searches,
not a complete aircraft design optimizer. Those require subsequent
aerodynamic and geometry validation gates.
