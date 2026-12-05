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
- Morph endpoints and midpoint for a single surface and multi-patch aircraft.
- Rejection of incompatible patch IDs, roles, parent relationships, and parameter grids.
- Scalar morph-parameter bounds.
- RCAIDE VLM camber-line adapter station spacing, chord/taper scaling, side mirroring including nonzero wing Y origin, and vertical-wing coordinate mapping using synthetic RCAIDE-like objects.
- Native-node parity comparison/reporting, including mismatch and invalid-input handling.
- Rejection of unsupported symmetry flags and non-neutral control-surface deflections.
- Degenerate edge and panel detection at surface and aircraft-patch levels.
- Optional JAX automatic derivative checks against analytic derivatives and central finite differences, including a jitted multi-patch objective.

## Native RCAIDE integration validation

With the pinned upstream submodule initialized and its dependencies installed, run:

    python scripts/validate_rcaide_vlm_adapter.py --vehicle 737
    python scripts/validate_rcaide_vlm_adapter.py --vehicle bwb

This invokes RCAIDE's own wing lattice and VLM wing-node generator and compares every node with the project adapter. It is intentionally separate from the lightweight CI job, which does not install RCAIDE's full source/dependency stack.

## Continuous integration

The GitHub Actions workflow installs the project with both test and JAX extras on Python 3.11 and runs the complete lightweight pytest suite. The latest previously recorded run reported 37 passed; the new native-node comparison unit tests and symmetry-origin regression tests require a fresh CI run.

## Interpretation and remaining validation

Passing the automated suite validates the numerical data model, common-grid operations, synthetic adapter transforms, geometry degeneracy checks, comparison/reporting logic, and tested JAX derivatives.

The native integration script is the gate for exact agreement with the pinned RCAIDE wing-node generator. Neither lightweight tests nor node parity validates full-thickness surface quality, fuselage/BWB outer-mold-line geometry, patch seams, self-intersections, aerodynamic coefficients, Mission derivatives, or optimization convergence. Those require separate integration tests and reference cases.
