# Validation protocol

## Local setup

    python -m pip install -e ".[test]"
    python -m pytest -q

To enable the optional JAX derivative tests:

    python -m pip install -e ".[test,jax]"
    python -m pytest -q

## Current automated coverage

- Normalized parameter-grid validation and SectionedSurface point-array shape checks.
- Exact common-grid resampling for affine coordinate fields.
- Spanwise surface slicing and named partitioning, including shared interpolated patch boundaries.
- Explicit 737/BWB-style source patch mapping to canonical patch IDs, fixed-grid resampling, endpoint preservation, orientation reversal and JAX differentiation.
- Source-derived provisional 737/BWB span-cutoff calculation and reference-pair assembly using synthetic vehicle objects.
- Morph endpoints and midpoint for a single surface and multi-patch aircraft.
- Rejection of incompatible patch IDs, roles, parent relationships, and parameter grids.
- Scalar morph-parameter bounds.
- RCAIDE VLM camber-line adapter station spacing, chord/taper scaling, side mirroring including nonzero wing Y origin, and vertical-wing coordinate mapping using synthetic RCAIDE-like objects.
- Native-node parity comparison/reporting, including mismatch and invalid-input handling.
- Extraction of both fuselage VLM sides from native-style node arrays and station parameterization.
- Vehicle-level patch inventory creation, stable IDs, role assignment and empty-input checks.
- Sectioned multi-patch VLM lattice assembly, RCAIDE field/strip indexing, panel normals, projected patch areas, case batching, and JAX gradients through morphed lattice fields.
- Rejection of unsupported symmetry flags and non-neutral control-surface deflections.
- Degenerate edge and panel detection at surface and aircraft-patch levels.
- Explicit seam declarations, endpoint correction estimates, node-matched seam projection, reversed edge orientation, shared-corner conflict rejection, raw seam residuals, nondimensional mean-squared penalties, and exact seam closure across intermediate morph parameters.
- Optional JAX automatic derivative checks against analytic derivatives and central finite differences, including jitted multi-patch, seam-constrained projection, and seam-penalty objectives.

## Native RCAIDE integration validation

With the pinned upstream submodule initialized and its dependencies installed, run:

    python scripts/validate_rcaide_vlm_adapter.py --vehicle 737
    python scripts/validate_rcaide_vlm_adapter.py --vehicle bwb

This invokes RCAIDE's own wing lattice and VLM wing-node generator and compares every node with the project adapter. It is intentionally separate from the lightweight CI job, which does not install RCAIDE's full source/dependency stack.

Inspect the native VLM patch inventory for each reference vehicle with:

    python scripts/inspect_rcaide_vehicle_vlm_geometry.py --vehicle 737
    python scripts/inspect_rcaide_vehicle_vlm_geometry.py --vehicle bwb

Prepare the provisional 737/BWB canonical pair with:

    python scripts/prepare_737_bwb_morph_pair.py
    python scripts/prepare_737_bwb_morph_pair.py --body-cutoff-tag Fuel_Wall

This step assembles aligned point arrays, reports unconstrained seam gaps and endpoint correction magnitudes, and compares unconstrained versus midpoint-projected seam closure and patch quality at alpha = 0, 0.25, 0.5, 0.75 and 1.0. The projection changes open endpoint boundaries; its correction report must be reviewed before interpreting the projected geometries as reference endpoints. This step still does not validate overlap, self-intersection, full physical-surface watertightness, or aerodynamic equivalence.

## Continuous integration

The GitHub Actions workflow installs the project with both test and JAX extras on Python 3.11 and runs the complete lightweight pytest suite. Native RCAIDE integration scripts are not executed in standard CI because RCAIDE's full source/dependency stack is not installed there.

## Interpretation and remaining validation

Passing the automated suite validates the numerical data model, common-grid operations, synthetic adapter transforms, geometry degeneracy checks, comparison/reporting logic, spanwise partitioning, explicit correspondence preparation, seam projection and tested JAX derivatives.

The native integration script is the gate for exact agreement with the pinned RCAIDE wing-node generator. Neither lightweight tests nor wing-node parity validates the new multi-patch VLM distribution against native RCAIDE VD fields, full-thickness surface quality, fuselage/BWB outer-mold-line geometry, patch seams, self-intersections, aerodynamic coefficients, Mission derivatives, or optimization convergence. The sectioned VLM bridge therefore remains a tested field assembler, not yet a validated end-to-end aerodynamic coupling. Those require separate integration tests and reference cases.
