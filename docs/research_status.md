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
5. Jointly optimize layout geometry, aerodynamic trim, weight/CG, control allocation and RCAIDE Mission performance.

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

Implemented on feature/bwb-mission-control-allocation (branched from feature/cross-layout-control-allocation):

- Fixed-grid SectionedSurface representation, common-grid resampling, spanwise slicing/partitioning, and NumPy/JAX pointwise morphing.
- Multi-patch AircraftGeometry with stable patch IDs, roles, component identity, side, symmetry and vortex-lift metadata.
- Explicit source-to-canonical patch correspondence builder with per-endpoint span selection, orientation control, and fixed-grid resampling.
- Provisional 737-to-BWB correspondence builder deriving the 737 fuselage/wing cutoff and BWB body cutoff from the pinned reference vehicle metadata.
- RCAIDE wing VLM camber-line import for neutral control-surface configurations, including native xz-symmetry handling of nonzero Y origins.
- Native RCAIDE wing VLM node-parity validator for 737 and BWB reference wings.
- Import of both sides of RCAIDE's simplified fuselage VLM lifting-plane lattice.
- Vehicle-level VLM patch inventory importer for conventional and BWB reference vehicles, including horizontal/vertical-tail classification, native component ordering and static control-surface deflections.
- Optional segment-tag-driven BWB VLM split into centerbody and outer-wing patches (for example, Cabin_Wall or Fuel_Wall).
- Explicit PatchSeam declarations with maximum/RMS gap metrics and intermediate-alpha seam evaluation.
- Equal-weight, JAX-compatible midpoint projection for explicitly declared, node-matched patch seams, including endpoint correction reports.
- JAX-compatible seam residual vectors and a nondimensional mean-squared penalty for use in gradient-based objectives.
- Sectioned multi-patch to RCAIDE VLM lattice assembly with fixed panel topology, case batching, and JAX-differentiable lattice fields.
- Per-patch degeneracy checks at endpoint and intermediate morph states.
- Cutoff-aware C1/G1 seam tangent diagnostics using second-order one-sided finite differences, including the native 737/BWB reference seam parameter scales.
- JAX-differentiable, nondimensional C1 seam residuals and penalty terms for use in gradient-based geometry objectives.
- A minimum-displacement, JAX-compatible discrete C1 seam projection with correction metrics, overlap guards, post-projection intersection checks, and alpha-dependent transverse scales for moving 737/BWB cutoffs.
- A bounded JAX/Adam optimization interface combining cross-layout morph fraction, optional low-order shape modes, VLM lattice fields, seam penalties/projections, and geometric regularization.
- A native RCAIDE VLM objective bridge that groups mirrored sides into physical wing components, excludes fuselage lifting-plane patches from geometry.wings, and accepts differentiable reference-area/span/chord providers.
- Explicit native VLM patch ordering in both the lattice adapter and MorphOptimizationProblem, preserving wing/tail/fuselage ordering for full-aircraft analyses.
- Non-adjacent self- and cross-patch triangle intersection screening with AABB broad phase, coplanar overlap detection, seam-topology contact filtering, and intermediate-morph evaluation.
- GitHub Actions CI with NumPy and JAX tests.
- Automated native BWB segment-cutoff scan with tangent mismatch, seam-gap, intersection, degenerate-triangle, C1-penalty, and centerbody camber-area ranking.
- Native RCAIDE VLM morph sequences pass at five fractions for Cabin_Wall and the lower-mismatch fuselage_section_3 candidate, both with 912 panels.
- For fuselage_section_3, the C1 projection's maximum interior correction is 7.57 mm; post-projection C1 residuals are at roundoff, no new intersections appear, and native VLM coefficients change by less than 0.02% in the tested sequence.
- Dedicated native RCAIDE integration workflow that checks out the pinned upstream submodule, runs 737/BWB wing and fuselage node checks plus VLM field parity, and archives machine-readable reports.
- Pinned native RCAIDE wing/fuselage node parity and 737/BWB wing VLM solver-input field/topology parity have passed at the current reference discretization.
- Full-vehicle native VLM lattice assembly passes for both reference aircraft: 1,344 panels for the 737 (main wing, horizontal/vertical tails and simplified fuselage lifting plane) and 768 panels for the BWB (blended wing and twin vertical tails).
- Full-vehicle native RCAIDE VLM coefficients match the sectioned multi-patch model to floating-point roundoff at Mach 0.30 and 3 degrees angle of attack for both aircraft, including the horizontal-tail dynamic-pressure flag.
- Corrected the BWB twin vertical-tail symmetry transform to mirror the nonzero component Y origin together with the local coordinates.
- Added an explicit local-frame split/merge correspondence from the 737 central fin to the BWB twin fins. Source proxies are transferred into each target root frame; target twins are merged into a central-fin continuation proxy, with fixed-grid resampling and chord/span scaling.
- Identified and documented a pinned upstream fuseform area-accumulator defect: the negative-side fuselage lifting-plane area is doubled in native metadata. The project adapter retains the physically correct per-side area and the validation reports the discrepancy explicitly.
- Native subsonic RCAIDE VLM geometry gradients passed central finite-difference checks at 80 panels, both with C0-only and dynamic-scale C1 projection active: relative errors about 1.2e-6 for CLift, 1.5e-6 for induced drag, and 2.6e-7 for CM.
- The complete MorphOptimizationProblem -> native RCAIDE VLM scalar objective gradient also matches central finite differences at about 1.2e-6 relative error for the C1-projected morph.
- Added endpoint sensitivity-based control allocation for the BWB elevator/flap/aileron set. Native RCAIDE VLM measurements determine an orthogonal control mix; the 737/BWB endpoint and midpoint trims converge, and the trimmed induced-drag JAX gradient matches central finite differences with 3.95e-7 absolute error.
- Added a trim-coupled outer optimizer: flight alpha and the first elevator/elevon mode are solved implicitly at every objective evaluation, while layout fraction and additional geometry modes remain bounded design variables. Tanh parameterization enforces flight-alpha and control-mode bounds.
- Added native RCAIDE sequential climb/cruise/descent mission builders for the 737, an explicitly documented 50% planform-transition hybrid, and BWB. Each segment solves axial/vertical force equilibrium, while cruise pitching moment and mission-wide static margin/control/weight/CG/fuel/range metrics are exposed to the optimizer.
- Added a unified SLSQP design layer spanning wing span/chord/sweep/twist, transition layout fraction, horizontal-tail area (tube-and-wing cases), payload mass, payload loading station, elevator command and mission conditions. Range maximization is constrained by force trim, zero pitching moment, static margin, CG drift, elevator travel, MTOW, payload and fuel reserve. Each candidate builds a fresh RCAIDE vehicle and mission.
- The joint-optimization workflow now performs one full native Mission smoke evaluation per layout with inner pitch-moment trim on every push; a manually dispatched run performs the expensive finite-difference SLSQP optimization. This checks the optimizer's moment-balanced mission path without running the full finite-difference search in routine CI.
- The optimizer has an optional --pitch-moment-trim mode. It removes the outer elevator design variable, enables the inner bounded elevator unknown and moment_y residual in every Mission segment, and constrains the actual total-moment equation residual. The manually dispatched workflow exposes this as a boolean input.
- Promoted BWB inboard elevator, flap and aileron pitch commands to independent native Mission design variables. The flap retains its native symmetric type and the aileron is converted to a synchronized RCAIDE Elevon; mission outputs now report per-surface travel and combined pitch-control effort, with per-surface and aggregate travel constraints.
- Native Mission validation now checks distinct component-type condition channels and nonzero BWB control commands, guarding against overwritten same-type surrogate derivatives.
- Added a configurable mission-wide aerodynamic pitch-moment bound and per-segment peak CM diagnostics; a zero cruise mean alone is no longer sufficient for optimization feasibility.
- Added an optional native RCAIDE inner pitch-trim mode: throttle, pitch angle and bounded elevator are solved together against force_x, force_z and moment_y in each climb/cruise/descent segment. The fixed-control baseline path remains available.
- Enabled VLM surrogate flags from the upstream control-surface registry for each vehicle before Mission setup. This is required for control derivatives to enter the surrogate: the pinned VLM analysis defaults all control flags to false; training normally enables registered channels, but explicit setup also covers reused/pretrained surrogate data where training is skipped.
- Inner moment trim now requests RCAIDE's full mass moments of inertia. The native flight-dynamics moment_y residual is normalized by Iyy, so a force-only weight-analysis configuration is insufficient for this equation.
- Both force-only and full pitch-moment trim use RCAIDE's bounded SLSQP mission solver. The pitch-trim path adds one elevator unknown and one moment_y residual per control point, and requests full inertia so the residual is physically defined.
- Added state-indexed control-effectiveness schedules over named design/flight features (layout fraction, Mach, angle of attack and CG), central-difference Jacobian estimation, bounded weighted least-squares allocation, actuator saturation reporting and an explicit no-extrapolation envelope check. Native RCAIDE VLM derivative fields (including the Elevon pitch-channel suffix) can now be extracted directly into the schedule. Mission-history adapters build samples from layout fraction, Mach, alpha and CG at every climb/cruise/descent control point, and combine 737, transition and BWB histories into one cross-layout schedule; a vehicle-side helper now applies an allocated command to a fresh RCAIDE vehicle, and the standard Mission builder accepts distinct climb/cruise/descent command maps through RCAIDE Diffed_Data Configs, explicitly refreshing the configuration diff after setting surface commands. A native BWB integration probe now builds a common elevator/flap effectiveness schedule from actual 737, transition and BWB VLM derivative histories, allocates separate elevator/flap commands for climb, cruise and descent, applies them through RCAIDE Configs, and verifies the returned condition histories. The full inner pitch-trim test runs separately so failures remain attributable to one integration layer. The standard Mission builder now warm-starts each downstream segment from the previous converged segment's final mission/network unknowns, clips seeds to the target segment bounds, and records the hand-off. This is an initial-guess transfer, not a hard inter-segment continuity constraint.
- Added a native Mission geometry-injection adapter: fixed-topology whole-vehicle morph coordinates are converted into per-segment RCAIDE VLM distributions with panel activation weights, while the upstream no-surrogate VLM force/moment evaluation remains intact. The matching native stability neutral-point calculation is redirected to the morphed lifting surfaces (excluding fuselage panels when RCAIDE's NACA fuselage correction is active).
- Added endpoint-aware control-surface displacement modes to the Mission VLM adapter. The primary native VLM call reads segment-assigned elevator/flap/aileron commands from Mission conditions; RCAIDE's synthetic finite-difference probes read the temporarily perturbed carrier Vehicle control surfaces. Both paths rebuild the same morphed lattice with the source-to-target displacement basis, so inner trim unknowns and control derivatives act on the morphed geometry. The joint optimizer now rebuilds the geometry pair and control modes from each candidate planform, uses fixed morph fractions for 737/BWB and the design layout fraction for the transition, and rejects a converged Mission if either morphed aerodynamic or stability VLM was not actually called. Mission solver controls such as elevator can vary at each control point; the VLM adapter rebuilds case-dependent lattice rows for nodewise commands. Fixed Config commands for non-solver surfaces remain segment-level. The hinge model is a local linearization about zero deflection, not an exact large-angle OML hinge solver.
- The carrier Vehicle still supplies mass, propulsion, reference dimensions, parasite drag and fuselage correction; this is not yet a full OML/structural/propulsion morph.
- Native integration scripts initialize RCAIDE wing planforms before parity checks; auxiliary CS metadata is reported separately because the pinned upstream helper uses a root-chord averaging expression that is not consumed by VLM.

Still pending:

- Extend the current climb/cruise/descent mission profiles with takeoff ground run, landing roll, approach, alternate and dispatch-reserve segments; validate against independent aircraft performance references.
- Extend the validated camber-sheet intersection screen to full-thickness OML upper/lower skins, leading/trailing-edge closures, and fuselage-body surfaces.
- Confirm that fuselage_section_3 is the physically correct BWB centerbody boundary; its geometric C1 metrics are promising, but component semantics and reference-aircraft design intent still need engineering review.
- Validate the physical trimming/constraint strategy needed to close the 737 fuselage-to-wing interface.
- The 50% transition mission vehicle is a screening hybrid retaining the 737 fuselage, engines and vertical tail while expanding the main-wing planform and reducing horizontal-tail area; it is not a structurally validated BWB OML.
- The joint optimizer now uses a payload loading-station shift that updates RCAIDE cabin/cargo component origins and rebuilds passenger-layout geometry before component CG analysis. This is a simplified loading schedule, not a full passenger-by-passenger loading model.
- Full-vehicle native VLM JAX gradients now pass central finite-difference checks for both 737 and BWB, including tails and the 737 simplified fuselage lifting plane. Relative coefficient-gradient errors are 1e-9 to 1e-11; the combined objective errors are 3.34e-8 (737) and 2.78e-9 (BWB).
- Replace the 50% screening hybrid with a physically validated full-OML transition vehicle that preserves component mass, propulsion, fuel-tank and control-system topology.
- Extend the central-fin-to-twin-fin split/merge mapping to the horizontal-tail/centerbody transition, then validate topology-weighted VLM and surface-interaction constraints throughout the morph.
- Add explicit inter-segment control-command continuity and actuator-rate constraints; the current warm-start transfers solver initial guesses but does not enforce command continuity.
- Replace the current span/root-chord scale variables with full cross-layout section and component-topology variables; connect the validated JAX implicit-trim sensitivities to RCAIDE's mission-derivative optimization route.
