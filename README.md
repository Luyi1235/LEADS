# LEADS — Cross-Layout Morphing for RCAIDE

Research workspace for developing differentiable cross-layout aircraft geometry and optimization on top of RCAIDE.

## Pinned upstream baseline

- Upstream repository: [leadsgroup/RCAIDE_LEADS](https://github.com/leadsgroup/RCAIDE_LEADS)
- Upstream branch selected: `develop-compute_acceleration`
- Pinned upstream commit: `32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469`
- Pinned source: [RCAIDE at the selected commit](https://github.com/leadsgroup/RCAIDE_LEADS/tree/32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469)

The baseline is pinned to make local validation reproducible. Do not silently advance it. Any baseline update must be reviewed and recorded. The source is tracked as a Git submodule at `upstream/RCAIDE_LEADS`.

## Research objective

Develop a fixed-topology, section-based morphing representation that can:

1. Map reference aircraft layouts into a common spanwise/chordwise section representation.
2. Generate continuous intermediate geometries with explicit geometric validity checks.
3. Preserve mesh topology and array shapes during a JAX-compiled evaluation.
4. Pass the resulting geometry into RCAIDE's VLM/JAX pathway.
5. Progressively connect geometry and aerodynamic derivatives to Mission and optimization workflows.

The initial implementation does **not** depend on Signed Distance Functions (SDF). SDF may be evaluated later as an optional geometry/constraint tool if section-based morphing proves insufficient.

## Implemented foundation

The first code increment is in `cross_layout_morphing/`:

- `geometry.py`: validated section geometry, canonical resampling, fixed-shape layout morphing, geometric validity flags, planform area, and mean aerodynamic chord.
- `rcaide_adapter.py`: conversion to a fixed-segment RCAIDE `Main_Wing` and numeric updates that preserve segment topology.
- `tests/`: NumPy geometry tests and optional JAX gradient/JIT tests.
- `docs/cross_layout_morphing.md`: representation, workflow, RCAIDE interface notes, and current limitations.

The implementation currently morphs planform section fields (leading-edge coordinates, chord, twist, thickness ratio, span, and origin). Airfoil coordinate morphing, control surfaces, fuselage geometry, structural analysis, Mission integration, and aerodynamic validation remain future work. The adapter's default airfoil is the RCAIDE flat-plate fallback; airfoil objects may be supplied as fixed per-section assignments.

## Install and test

```bash
python -m pip install -e '.[test,ad]'
python -m pytest -q
```

The JAX extra is optional. NumPy-only geometry and validation do not require JAX.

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
