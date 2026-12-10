# LEADS — Cross-Layout Morphing for RCAIDE

Research workspace for developing differentiable cross-layout aircraft geometry and optimization on top of RCAIDE.

## Pinned upstream baseline

- Upstream repository: [leadsgroup/RCAIDE_LEADS](https://github.com/leadsgroup/RCAIDE_LEADS)
- Upstream branch selected: `develop-compute_acceleration`
- Pinned upstream commit: `32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469`
- Pinned source: [RCAIDE at the selected commit](https://github.com/leadsgroup/RCAIDE_LEADS/tree/32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469)

The baseline is pinned to make local validation reproducible. Do not silently advance it. Any baseline update must be reviewed and recorded.

## Research objective

Develop a fixed-topology, section-based morphing representation that can:

1. Map reference aircraft layouts into a common spanwise/chordwise section representation.
2. Generate continuous intermediate geometries with explicit geometric validity checks.
3. Preserve mesh topology and array shapes during a JAX-compiled evaluation.
4. Pass the resulting geometry into RCAIDE's VLM/JAX pathway.
5. Progressively connect geometry and aerodynamic derivatives to Mission and optimization workflows.

The initial implementation will **not** depend on Signed Distance Functions (SDF). SDF may be evaluated later as an optional geometry/constraint tool if section-based morphing proves insufficient.

## Planned repository structure

- `upstream/RCAIDE_LEADS/`: pinned upstream RCAIDE source (Git submodule).
- `cross_layout_morphing/`: project-owned implementation and adapters.
- `tests/`: unit, numerical, geometry, and JAX derivative tests.
- `docs/`: architecture notes, assumptions, validation protocol, and development log.

## Clone

Clone this repository and retrieve the pinned upstream submodule:

```bash
git clone --recurse-submodules https://github.com/Luyi1235/LEADS.git
cd LEADS
```

If cloned without submodules:

```bash
git submodule update --init --recursive
```

## Development rules

- Keep upstream RCAIDE code unchanged unless a specific integration patch is justified.
- Prefer project-owned adapters and modules before modifying upstream internals.
- Keep mesh topology and array shapes fixed within a JAX-compiled evaluation.
- Validate JAX derivatives against central finite differences.
- Do not claim aerodynamic or mission-level validity from geometry-only tests.
- Record test commands, environment, results, and known limitations.
- Keep all development on feature branches; do not develop directly on `main`.

## Initial implementation status

The first project-owned section-based foundation is available on `feature/section-based-cross-layout`:

- `cross_layout_morphing/representation.py`: fixed-size section representation, RCAIDE wing-segment resampling, layout blending, and reference-surface evaluation.
- `cross_layout_morphing/validation.py`: host-side geometry validity diagnostics.
- `tests/test_section_representation.py`: initial representation, blending, and validity tests.
- `docs/cross_layout_architecture.md`: data contract, pipeline, limitations, and next integration milestones.

This is a geometry-representation foundation only. Airfoil camber extraction, control-surface handling, RCAIDE VLM lattice adaptation, JAX derivative verification, and Mission integration remain outstanding. No upstream RCAIDE files have been modified. Tests have not yet been run in a configured RCAIDE/JAX environment.
