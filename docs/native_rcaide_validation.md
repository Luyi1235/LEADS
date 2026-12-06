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
   checks.
5. validate_morphed_737_bwb_vlm.py runs the native VLM solver on both the raw
   linear morph and the C1 tangent-projected candidate at each requested
   fraction, reporting reference quantities and coefficients separately.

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

The native integration workflow run on 2026-12-06 (run #9, project commit
f1152eef6b857d23e8c97ea59cdae29f303dc1e7) completed successfully against the
pinned RCAIDE submodule.

For the current 737/BWB canonical four-patch reference pair:

- Both centerbody-to-outer-wing endpoint seams had zero maximum/RMS gap on
  both layouts, with zero midpoint-projection correction.
- The unconstrained seam penalty was zero at alpha = 0, 0.25, 0.5, 0.75,
  and 1.0.
- No non-adjacent panel self-intersections were reported within any of the
  four patches at those five fractions, either before or after seam projection.
- C1 derivative mismatch and cross-patch intersection reports are emitted
  at each sample. The centerbody symmetry-plane contact is explicitly declared.
  A separate C1 tangent-projected candidate is checked for panel quality,
  self-intersections and cross-patch overlap; it is not automatically accepted
  as physically valid.
- The native VLM solver completed all five raw linear morph fractions with
  912 panels and finite coefficients. The new paired C1-projected VLM comparison
  is being added as a separate validation result; it must not be conflated with
  the previously recorded raw-morph coefficients.

This confirms positional seam closure for the selected VLM camber-surface
correspondence and the absence of detected within-patch camber-surface
self-intersections at the sampled fractions. The newly emitted C1 and
cross-patch reports require review; they do not yet establish full OML
continuity or trimmed whole-aircraft aerodynamic equivalence.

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

The native node checks should pass at the requested tolerances before field
parity is interpreted. A field-parity failure must be diagnosed by field and
topology report; do not loosen tolerances merely to obtain a green result.

## What this does not establish

These checks validate native lattice node and field assembly parity for the
tested reference discretizations. The self-intersection report is patch-local; it does not test intersections
between distinct patches. These checks do not establish full aircraft
aerodynamic coefficient parity, physical 737-to-BWB outer-mold-line continuity,
watertightness, cross-patch/OML self-intersection freedom, trim feasibility,
mission performance, or optimizer convergence. Those require subsequent
aerodynamic and geometry validation gates.
