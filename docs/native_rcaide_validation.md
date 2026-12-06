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
   compare sectioned-builder VLM fields and static topology against native
   RCAIDE-generated vortex distributions.
4. prepare_737_bwb_morph_pair.py records the provisional patch inventory,
   endpoint seam gaps, endpoint projection corrections, intermediate seam
   penalties, and patch-quality metrics.

Machine-readable reports and the Python environment snapshot are uploaded as
the rcaide-native-validation workflow artifact, including when a validation
step fails.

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
tested reference discretizations. They do not establish full aircraft
aerodynamic coefficient parity, physical 737-to-BWB outer-mold-line continuity,
watertightness, non-adjacent self-intersection freedom, trim feasibility,
mission performance, or optimizer convergence. Those require subsequent
aerodynamic and geometry validation gates.
