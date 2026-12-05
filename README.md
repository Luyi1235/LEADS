# LEADS — Cross-Layout Morphing for RCAIDE

Research workspace for developing differentiable cross-layout aircraft geometry and optimization on top of RCAIDE.

## Pinned upstream baseline

- Upstream repository: https://github.com/leadsgroup/RCAIDE_LEADS
- Upstream branch selected: develop-compute_acceleration
- Pinned upstream commit: 32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469
- Source: https://github.com/leadsgroup/RCAIDE_LEADS/tree/32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469

The upstream source is included as a Git submodule at upstream/RCAIDE_LEADS. The commit is pinned for reproducible validation; do not silently advance it.

## Research objective

Develop a fixed-topology, section-based morphing representation that can:

1. Map reference aircraft layouts into a common spanwise/section-curve parameterization.
2. Generate continuous intermediate geometries with explicit geometric validity checks.
3. Preserve mesh topology and array shapes during JAX-compiled evaluations.
4. Connect the resulting geometry to RCAIDE's VLM/JAX pathway.
5. Progressively connect geometry and aerodynamic derivatives to Mission and optimization workflows.

The first implementation deliberately does not depend on Signed Distance Functions (SDF). SDF may be evaluated later as an optional geometry or constraint tool if section-based morphing proves insufficient.

## Repository layout

- upstream/RCAIDE_LEADS/: pinned upstream RCAIDE source (Git submodule).
- cross_layout_morphing/: project-owned implementation and adapters.
- tests/: numerical, geometry, and optional JAX derivative tests.
- docs/: architecture assumptions and validation protocol.

## Clone

    git clone --recurse-submodules https://github.com/Luyi1235/LEADS.git
    cd LEADS

If the repository was cloned without submodules:

    git submodule update --init --recursive

## Development rules

- Keep upstream RCAIDE code unchanged unless a specific integration patch is justified.
- Prefer project-owned adapters and modules before modifying upstream internals.
- Keep mesh topology and array shapes fixed within a JAX-compiled evaluation.
- Validate JAX derivatives against central finite differences.
- Do not claim aerodynamic or mission-level validity from geometry-only tests.
- Record test commands, environment, results, and known limitations.
- Work on feature branches; do not develop directly on main.

## Current status

The section-based surface representation, common-grid resampling, array-only morphing kernel, and multi-patch aircraft container are implemented on the feature branch. RCAIDE vehicle import/export, VLM lattice conversion, aerodynamic validation, and Mission/optimizer integration remain future work.
