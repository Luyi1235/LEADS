# Validation protocol

## Local setup

    python -m pip install -e ".[test]"
    pytest -q

To enable the optional JAX derivative tests:

    python -m pip install -e ".[test,jax]"
    pytest -q

## Tests introduced in the first increment

- Parameter-grid validation and normalized endpoints.
- Section point-array shape validation.
- Exact resampling of affine coordinate fields.
- Exact morph endpoints and midpoint.
- Rejection of incompatible endpoint grids.
- Scalar morph-parameter bounds.
- Optional JAX automatic derivative check against an analytic derivative.
- Optional JAX automatic derivative check against central finite differences.

## Interpretation

Passing these tests validates only the numerical section representation and pointwise morphing kernel. It does not validate imported aircraft geometry, surface quality, VLM results, Mission derivatives, or optimization convergence. Those require separate integration tests and reference cases.
