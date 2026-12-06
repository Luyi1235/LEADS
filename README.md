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
- cross_layout_morphing/: project-owned geometry, adapters, correspondence and morphing kernels.
- scripts/: standalone RCAIDE integration-validation and inspection scripts.
- tests/: numerical, geometry, adapter, correspondence, and optional JAX derivative tests.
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

Implemented on feature/cross-layout-morphing:

- Fixed-grid SectionedSurface representation, common-grid resampling, spanwise slicing/partitioning, and NumPy/JAX pointwise morphing.
- Multi-patch AircraftGeometry with stable patch IDs, roles, and parent metadata.
- Explicit source-to-canonical patch correspondence builder with per-endpoint span selection, orientation control, and fixed-grid resampling.
- Provisional 737-to-BWB correspondence builder deriving the 737 fuselage/wing cutoff and BWB body cutoff from the pinned reference vehicle metadata.
- RCAIDE wing VLM camber-line import for neutral control-surface configurations, including native xz-symmetry handling of nonzero Y origins.
- Native RCAIDE wing VLM node-parity validator for 737 and BWB reference wings.
- Import of both sides of RCAIDE's simplified fuselage VLM lifting-plane lattice.
- Vehicle-level VLM patch inventory importer for conventional and BWB reference vehicles.
- Optional segment-tag-driven BWB VLM split into centerbody and outer-wing patches (for example, Cabin_Wall or Fuel_Wall).
- Explicit PatchSeam declarations with maximum/RMS gap metrics and intermediate-alpha seam evaluation.
- Equal-weight, JAX-compatible midpoint projection for explicitly declared, node-matched patch seams, including endpoint correction reports.
- JAX-compatible seam residual vectors and a nondimensional mean-squared penalty for use in gradient-based objectives.
- Sectioned multi-patch to RCAIDE VLM lattice assembly with fixed panel topology, case batching, and JAX-differentiable lattice fields.
- Per-patch degeneracy checks at endpoint and intermediate morph states.
- Host-side non-adjacent panel self-intersection checks for each patch, including intermediate morph fractions; these are camber-surface checks, not full OML certification.
- Differentiable C1 seam derivative residuals and a JAX-compatible penalty, with explicit transverse parameter scales and host-side continuity metrics.
- A differentiable C1 tangent-projection candidate that preserves seam positions and adjusts adjacent interior rows/columns; the resulting geometry is rechecked independently.
- Cross-patch triangle intersection checks that distinguish declared seam contact from point/segment/area intersections; the 737/BWB centerbody symmetry-plane root edge is declared explicitly.
- GitHub Actions CI with NumPy and JAX tests.
- Dedicated native RCAIDE integration workflow that checks out the pinned upstream submodule, runs 737/BWB wing and fuselage node checks plus VLM field parity, and archives machine-readable reports.
- Pinned native RCAIDE wing/fuselage node parity and 737/BWB wing VLM solver-input field/topology parity have passed at the current reference discretization.
- Latest native integration run #54 passed all 17 steps against the pinned RCAIDE submodule.
- C0 seam gaps are zero; the explicit symmetry seam removes legitimate root-edge contacts from cross-patch collision reports. No within- or cross-patch camber-surface intersections were detected at five morph samples.
- C1 tangent projection drives physical centerbody/outer-wing derivative mismatch to numerical roundoff at all five samples; projected meshes retain positive panel areas and no detected intersections.
- Native RCAIDE VLM completed raw, C1-projected, and faired geometry variants with finite coefficients. The C1 projection coefficient sensitivity is small in this four-patch model.
- JAX derivatives through native VLM match central finite differences to relative errors below 6.4e-10 for both linear and C1-constrained morphs.
- Scalar JAX/L-BFGS-B optimization converged for both geometry modes (alpha = 0.8472 linear; 0.8422 C1-constrained) when maximizing CL/CDi at fixed Mach 0.30 and 3-degree angle of attack.
- Matched-lift/tip-twist search evaluated 11 candidates; all were feasible. The best sampled candidate was alpha = 0.75 with a 2-degree tip-twist design, achieving 0.95864 m2 induced-drag area at the target 70 m2 lift area, with 0.2664 m maximum geometry displacement and 2.11-degree maximum G1 tangent-plane angle.
- Native integration scripts initialize RCAIDE wing planforms before parity checks; auxiliary CS metadata is reported separately because the pinned upstream helper uses a root-chord averaging expression that is not consumed by VLM.

- Endpoint-preserving distributed seam fairing and oriented G1 tangent-plane screening; native three-variant VLM comparison completed at five morph fractions.
- Matched-lift design search over layout fraction and symmetric outer-wing twist, with geometric feasibility checks, bracketed incidence matching, and a selected-candidate rebuild/re-solve. See [matched-lift optimization](docs/matched_lift_optimization.md). Native CI validation is tracked separately from unit tests.

Still pending:

- Validate the estimated C1 transverse scales against physical full-thickness OML parameterizations and establish mesh-refined continuity tolerances.
- Extend positional and derivative continuity checks to full-thickness OML geometry.
- Expand native VLM validation beyond the current four-patch wing/centerbody case to include tails, an appropriate body-lift model, and physically trimmed conditions.
- Extend cross-patch intersection checks from the four VLM camber patches to full-thickness OML surfaces and all aircraft components.
- Turn the current reference-pair reports into explicit regression gates for endpoint seam gaps, panel degeneracy, and within-patch self-intersections.
- Validate the physical trimming/constraint strategy needed to close the 737 fuselage-to-wing interface.
- Add full-thickness OML surface import and cross-patch intersection/watertightness checks.
- Extend the sampled layout/twist search into continuous multi-variable optimization with total drag, trim, structural constraints and full aircraft geometry.
- Integrate the optimized aircraft with RCAIDE Mission and propulsion analyses.
- Validate C1/G1 projection scales and fairing behavior against full-thickness OML geometry before using these corrections as accepted design operations.
