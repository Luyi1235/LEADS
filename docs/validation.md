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
- RCAIDE VLM camber-line adapter station spacing, chord/taper scaling, side mirroring, and vertical-wing coordinate mapping using synthetic RCAIDE-like objects.
- Rejection of unsupported symmetry flags and non-neutral control-surface deflections.
- Degenerate edge and panel detection at surface and aircraft-patch levels.
- Optional JAX automatic derivative checks against analytic derivatives and central finite differences, including a jitted multi-patch objective.

## Continuous integration

The GitHub Actions workflow installs the project with both test and JAX extras on Python 3.11 and runs the complete pytest suite. The latest successful run reported 37 passed.

## Interpretation and remaining validation

Passing the automated suite validates the numerical data model, common-grid operations, synthetic adapter transforms, geometry degeneracy checks, and tested JAX derivatives.

It does not validate imported reference aircraft geometry, exact agreement with the native RCAIDE VLM node arrays, full-thickness surface quality, patch seams, self-intersections, aerodynamic coefficients, Mission derivatives, or optimization convergence. Those require separate integration tests and reference cases.
