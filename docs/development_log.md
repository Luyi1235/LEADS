# Development log

## 2026-12-07 — Milestone 1: fixed-grid section kernel

### Added

- JAX-PyTree-compatible canonical SectionLayout.
- Linear resampling onto common normalized span/chord grids.
- Continuous morphing between layouts with fixed output shapes.
- Camber-surface reconstruction using RCAIDE's twist sign convention.
- Host-side geometry assertions and JAX-compatible validity flags.
- Lazy RCAIDE adapter for clean horizontal wings using upstream airfoil and
  segment-sweep interpolation helpers.
- Pinned upstream RCAIDE submodule declaration.

### Validation

- Command: pytest -q
- Result: 9 passed.
- Coverage: endpoint and midpoint morphing, common-grid resampling, fixed mesh
  shape, invalid chord detection, grid compatibility, JIT-compiled JAX gradient
  against central finite differences, JIT-compiled resampling, and RCAIDE adapter behavior against mocked upstream helper calls.

### Known limitations

- The RCAIDE adapter has not yet been exercised against a locally installed
  checkout of the pinned submodule in this environment.
- Dynamic section-field injection into generate_vortex_distribution and
  Compiled_Lattice_Cases is not implemented yet.
- No VLM, mission or optimization results are claimed by this milestone.


## 2026-12-08 — Milestone 2: dynamic RCAIDE VLM lattice injection

### Added

- NumPy/JAX section mesh builder for RCAIDE panel corners, bound vortices,
  control points, mesh nodes, strip chords and spanwise widths.
- Exact RCAIDE side ordering for XZ-symmetric wings (positive-y then mirrored
  negative-y side).
- Section-to-VLM reference area, span and mean aerodynamic chord calculations.
- Static grid validation for the current VLM chordwise-spacing assumption.
- Injection into selected wing slices of an assembled RCAIDE vortex
  distribution, retaining all topology/index metadata.
- Recalculation through upstream postprocess_vortex_distribution followed by
  broadcast to the original flow-case count.
- Wrapper that generates a standard RCAIDE vortex distribution and then
  injects one or more SectionLayout objects.

### Validation

- Added tests for panel/node/strip counts, mirrored-side coordinates,
  per-side planform area, VLM chordwise grid validation, topology preservation,
  upstream post-processing invocation, and JAX derivatives through generated
  panel fields.
- GitHub Actions (Python 3.11, NumPy, JAX): 15 passed.
- Tests load the pinned upstream postprocess_vortex_distribution implementation
  directly, check finite unit normals/chord lengths/strip incidence, and verify
  JAX derivatives through the complete injection and post-processing path.
- The injection fixture also checks that geometry is broadcast back to multiple
  flow cases without changing the static topology.

### Known limitations

- The full RCAIDE VLM solver has not yet been executed with an injected layout.
- Vehicle reference area, span and chord remain caller-managed; the helper
  section_reference_values returns consistent values.
- Moving control surfaces, vertical tails and fuselage morphing are unsupported.


### JAX-facing VLM interface

- Added `section_lattice_fields`, which returns the dynamic lattice arrays in
  the exact `VLM.LATTICE_FIELDS` order consumed by RCAIDE's compiled-case
  evaluator.
- Added a JIT/gradient test that runs the pinned upstream
  `postprocess_vortex_distribution` during tracing and compares its geometry
  derivative with a central finite difference.


## 2026-12-08 — Milestone 3: full VLM endpoint consistency

### Added

- A solver integration test that imports the pinned RCAIDE VLM,
  influence-coefficient, RHS and post-processing source files.
- Endpoint comparisons at morph fractions 0 and 1 for all RCAIDE
  LATTICE_FIELDS.
- Full VLM comparisons for lift, induced drag, pitching moment, panel
  pressure coefficient and circulation at both endpoints.
- An intermediate-layout finite-result check.
- SciPy as an explicit test dependency for the upstream NumPy VLM factorization.

### Validation scope

The test uses the actual pinned upstream aerodynamic solver. Unused package
imports for fuselage/rotor coupling are stubbed because this fixture contains
one isolated symmetric wing. Mission, viscous drag, rotor wake, control-surface
deflection and experimental validation remain outside this milestone.


### Full-solver automatic differentiation

- Added a JAX-jitted gradient test of the actual upstream VLM lift coefficient
  with respect to the cross-layout morph fraction.
- The test differentiates through section interpolation, lattice injection,
  upstream post-processing, the aerodynamic influence matrix, circulation
  solution and coefficient integration.
- The automatic derivative is checked against a central finite difference.
- GitHub Actions result for this milestone: 17 passed in 12.58 s.


### Upstream mesher parity strengthened

- Replaced the synthetic base-lattice fixture with a fixture passed through
  the pinned upstream generate_wing_vortex_distribution implementation.
- The endpoint test now compares the section injector against two independently
  generated upstream endpoint lattices, including the mirrored-side ordering,
  post-processed fields and full VLM outputs.
- The same upstream-generated base lattice is used by the JAX full-solver
  derivative test.
- GitHub Actions: 17 passed in 13.35 s.


### Multi-case VLM solve

- Added a three-condition angle-of-attack sweep using one section-morphed
  geometry and the pinned upstream VLM solver.
- The injected one-case lattice is repeated across the flight cases using the
  same leading-case convention as RCAIDE.
- Verified output shapes, finite lift/induced drag and increasing lift across
  the sweep.
- GitHub Actions: 18 passed in 14.28 s.


## 2026-12-08 — Milestone 4: RCAIDE analysis/Mission hook

### Added

- ContextVar-backed VLM dispatch that injects the selected section layouts
  into every VLM solve invoked by RCAIDE's existing non-surrogate evaluator.
- Analysis attachment helper that wraps initialize, captures the base
  vortex distribution, updates target-wing reference areas and replaces only
  the inviscid-wing process function.
- Multi-case lattice repetition so equilibrium and stability-derivative
  perturbation cases reuse the same morphed geometry.
- A regression test that routes an analysis-process call through the hook and
  compares all returned VLM outputs with a direct injected solve.

### Scope and limitations

- The hook retains RCAIDE's existing evaluate_no_surrogate implementation,
  including its drag-correction and stability-derivative workflow.
- Requires use_surrogate=False; control surfaces and vertical wings remain
  unsupported by the section injector.
- Aircraft-level reference area/span/chord remain caller-managed.
- The hook has been tested with the actual pinned VLM solver, but a complete
  Sequential_Segments Mission has not yet been executed with the morphed layout.
- GitHub Actions: 20 passed in 13.24 s.


## 2026-12-08 — Milestone 5: real Sequential_Segments mission

### Added

- A separate CI job that installs the exact pinned RCAIDE submodule and its
  declared dependencies, keeping the lightweight NumPy/JAX job unchanged.
- An end-to-end two-phase Sequential_Segments fixture: constant-rate climb
  followed by constant-speed, constant-altitude cruise.
- Real RCAIDE geometry, weights, atmosphere, planet, energy and VLM analyses.
- Instrumentation at the upstream VLM function boundary to assert that Mission
  evaluation passes the morphed lattice, repeated to the active control-point
  count, into every aerodynamic solve.
- Per-segment checks for converged Mission solver state, finite positive lift
  and finite non-negative induced drag.

### Scope

This is the first full Mission orchestration smoke test. The fixture is
kinematic and has no propulsion network or longitudinal thrust-balance
unknown. Both phases solve vertical force balance through pitch angle.
Powered mission performance, fuel burn, full trim and optimizer-level mission
derivatives remain future validation milestones.


### Mission integration CI result

- Full pinned-RCAIDE installation succeeded in the dedicated CI job.
- Real two-segment climb/cruise Mission test: 1 passed in 7.86 s.
- Existing NumPy/JAX unit and solver tests: 20 passed.
- Both climb and cruise segments converged their vertical force balance by
  solving pitch angle; the fixture intentionally has no propulsion network
  and does not claim longitudinal thrust balance or fuel-burn validation.


## 2026-12-08 — Milestone 6: powered Mission and fuel-burn validation

### Added

- A real RCAIDE Turbofan fixture sized with the pinned upstream
  `design_turbofan` cycle and off-design matching workflow (3000 N design
  thrust); no prescribed-thrust mock is used.
- A Jet-A `Non_Integral_Tank`, a real `Fuel_Line`, and a chemical
  `RCAIDE.Framework.Networks.Fuel` network connected to the turbofan.
- A powered two-phase climb/cruise Mission that activates both longitudinal
  and vertical force residuals and solves throttle and pitch angle in both
  phases.
- VLM-dispatch instrumentation at the persistent upstream target, preserving
  the ContextVar dispatcher while checking that all Mission aerodynamic
  evaluations receive the morphed, case-broadcast lattice.
- Assertions for Mission solver convergence, positive finite turbofan thrust,
  positive finite fuel flow, monotonically decreasing tank fuel mass, positive
  remaining fuel, and force residuals below 1e-4.

### Validation

- Lightweight NumPy/JAX suite: 20 passed, 1 skipped (12.45 s).
- Full pinned-RCAIDE Mission integration suite: 2 passed (11.57 s).
- The powered climb and cruise both converged with force_x and force_z active;
  the fuel tank depleted across both phases while remaining non-empty.
- The inlet-nozzle fixture uses a unit pressure ratio to avoid an artificial
  static-pressure recovery warning at the low-Mach design point.

### Scope and next boundary

This validates a small single-turbofan climb/cruise fixture and real Jet-A tank
depletion, not a calibrated aircraft performance model. Full six-degree-of-
freedom trim and moment balance, moving control surfaces, propulsion sizing
trade studies, Mission optimization and JAX derivatives through the complete
engine/Mission stack remain future milestones.


## 2026-12-08 — Milestone 7: differentiable powered Mission

### Added

- The powered Mission fixture now runs with RCAIDE's compiled root-finder
  Jacobian as well as the finite-difference Jacobian.
- The compiled-Jacobian path explicitly enables JAX 64-bit arithmetic and
  verifies that both climb and cruise converge.
- Compiled and finite-difference solutions are compared for throttle/pitch
  unknown vectors and final Jet-A tank mass.
- A section-layout design input (the outboard twist value) is differentiated
  through the compiled powered-cruise residual, including section geometry
  injection, the upstream VLM solve, and longitudinal/vertical force balance.
- The JAX directional derivative is compared with a central finite difference
  of the same compiled residual input path.

### Validation

- Unit/JAX suite: 20 passed, 1 skipped (12.26 s).
- Full pinned-RCAIDE Mission suite: 3 passed (58.21 s).
- CI run: https://github.com/Luyi1235/LEADS/actions/runs/48013079499
- Both CI jobs completed successfully.

### Interpretation and limitations

This is the first validated derivative from a section-layout design variable
through the powered Mission force residual. It establishes differentiability
of the residual path, not yet the total derivative of mission fuel burn or an
optimized design. The current fixture is a small single-turbofan aircraft;
six-degree-of-freedom moment trim, control-surface design variables, calibrated
performance validation and an outer optimization driver remain open work.
