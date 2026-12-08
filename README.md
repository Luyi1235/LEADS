# LEADS — Cross-Layout Morphing for RCAIDE

Research workspace for developing differentiable cross-layout aircraft geometry
and optimization on top of RCAIDE.

## Pinned upstream baseline

- Upstream repository: https://github.com/leadsgroup/RCAIDE_LEADS
- Upstream branch selected: develop-compute_acceleration
- Pinned upstream commit: 32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469
- Submodule path: upstream/RCAIDE_LEADS/

The baseline is pinned to make local validation reproducible. Do not silently
advance it. Any baseline update must be reviewed and recorded.

## Research objective

Develop a fixed-topology, section-based morphing representation that can:

1. Map reference aircraft layouts into a common spanwise/chordwise section representation.
2. Generate continuous intermediate geometries with explicit geometric validity checks.
3. Preserve mesh topology and array shapes during a JAX-compiled evaluation.
4. Pass the resulting geometry into RCAIDE's VLM/JAX pathway.
5. Progressively connect geometry and aerodynamic derivatives to Mission and optimization workflows.

The initial implementation does not depend on Signed Distance Functions (SDF).
SDF may be evaluated later as an optional geometry/constraint tool if
section-based morphing proves insufficient.

## Repository structure

- upstream/RCAIDE_LEADS/: pinned upstream RCAIDE source (Git submodule).
- cross_layout_morphing/: project-owned implementation and adapters.
- tests/: unit, numerical, geometry and JAX derivative tests.
- docs/: architecture notes, assumptions, validation protocol and development log.

## Clone

    git clone --recurse-submodules https://github.com/Luyi1235/LEADS.git
    cd LEADS

If cloned without submodules:

    git submodule update --init --recursive

## Development rules

- Keep upstream RCAIDE code unchanged unless a specific integration patch is justified.
- Prefer project-owned adapters and modules before modifying upstream internals.
- Keep mesh topology and array shapes fixed within a JAX-compiled evaluation.
- Validate JAX derivatives against central finite differences.
- Do not claim aerodynamic or mission-level validity from geometry-only tests.
- Record test commands, environment, results and known limitations.
- Keep all development on feature branches; do not develop directly on main.

## Implementation status

Two implementation milestones are present in `cross_layout_morphing/`:

1. A canonical fixed-grid section representation with common-grid resampling,
   differentiable layout blending, camber-surface reconstruction, geometric
   validity checks and an adapter from clean RCAIDE horizontal wings.
2. Dynamic injection of section geometry into existing RCAIDE vortex
   distributions. The injector retains static panel topology, recomputes
   geometry-dependent fields through the pinned upstream postprocessor and
   exposes `section_lattice_fields` in the exact `VLM.LATTICE_FIELDS` order
   for JAX-compiled closures.

The test suite covers NumPy/JAX geometry, the pinned RCAIDE wing mesher and
postprocessor, full VLM endpoint consistency, JAX derivatives through the
actual VLM solve, mirrored wings and multi-case broadcasting. A project-owned
hook attaches section morphing to RCAIDE's non-surrogate VLM analysis. The
full-RCAIDE CI job now runs both kinematic and powered two-phase
Sequential_Segments climb/cruise missions. The powered fixture uses a real
sized RCAIDE turbofan, Jet-A fuel tank and fuel line; it solves longitudinal
and vertical force balance through throttle and pitch angle, verifies morphed
VLM injection at each solve, and checks positive fuel flow and tank depletion.
The powered Mission also has a compiled-Jacobian path: its throttle/pitch
solution and final fuel mass are checked against finite differences, and a
section-layout twist derivative is checked through VLM and the powered Mission
force residual. This validates a residual derivative, not yet a total
fuel-burn derivative or an outer mission optimizer. Six-degree-of-freedom
moment trim, control-surface design variables and calibrated performance
validation remain future work.

See docs/architecture.md for the representation and integration contract.


## Current VLM integration

The project provides `section_mesh_fields`,
`inject_section_layouts_into_vortex_distribution`,
`generate_vortex_distribution_from_sections` and
`section_lattice_fields`. The last function returns a JAX-friendly tuple
matching RCAIDE's compiled VLM field order. See `docs/architecture.md` for
a minimal integration pattern, the static grid contract and reference-value
requirements.
