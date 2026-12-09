# Trim-coupled morph optimization

## Purpose

This layer closes the gap between the geometry optimizer and the implicit
native-VLM trim solver. A design evaluation must not be rewarded for low
induced drag at an untrimmed angle of attack or an unavailable control
deflection. Instead, flight alpha and one longitudinal control mode are solved
as equilibrium unknowns for every outer design.

## Variable partition

The trim morph model's shape mode zero is reserved for the 737 elevator to
BWB elevator/elevon control mode. Additional shape modes are outer-design
variables. The optimizer design vector is:

    [layout_fraction, shape_mode_1, ..., shape_mode_n]

The inner trim vector is:

    [flight_alpha_rad, control_mode_coefficient]

The native VLM provider design vector is:

    [layout_fraction, control_mode_coefficient, flight_alpha_rad,
     shape_mode_1, ..., shape_mode_n]

Use make_alpha_conditions_provider(..., design_index=2) when extra design
parameters are appended. Reference geometry and CG providers should read the
layout fraction at index zero.

## Bounded implicit trim

NativeVLMTrimProblem applies a smooth tanh map to bounded trim unknowns.
Flight-alpha bounds may be supplied explicitly or inherited from the
MorphOptimizationProblem when its flight-alpha slot is enabled. Control-mode
bounds default to the first shape-mode coefficient bounds. The returned
TrimResult.controls are physical alpha and control-mode values, not the
unconstrained root variables.

The first mode's coefficient bounds must represent physical radians when the
control basis is generated in metres per radian. For a multi-surface BWB mix,
individual surface deflections are the mode coefficient multiplied by their
allocation weights; verify every weighted surface command against its own
limit before accepting a configuration.

## Outer objective

TrimmedMorphOptimizationProblem minimizes trimmed induced drag with optional
control-effort and shape-mode regularization. A failed inner trim receives an
explicit penalty, and the result reports trim_converged independently from
outer optimizer convergence.

The implementation uses the existing bounded Adam pattern and differentiates
through the JAX custom-root implicit derivative. It is appropriate for
gradient-based continuation and shape studies in the validated subsonic VLM
scope. It is not a complete aircraft design optimizer: the layout fraction is
a continuation coordinate, and the shape modes must have physical
interpretations and validated bounds.

## Mission boundary

The pinned RCAIDE Mission framework uses sequential segments and native
analysis containers. Its standard mission design problem can differentiate
fuel-burn/range outputs at a converged mission state, but the current
cross-layout VLM geometry is still a camber-sheet model. A physically valid
Mission bridge requires a vehicle builder that updates full planform/section
geometry, component mass properties, propulsion and control-system metadata
for each design. Until those are available, mission results must not be
inferred from the current VLM-only trim objective.


## RCAIDE Mission candidate evaluation

The project now includes a host-side RCAIDEMissionEvaluator for independent
mission validation. It uses explicit factories to build a fresh RCAIDE vehicle,
vehicle analyses and one Sequential_Segments mission for each candidate.
A metrics extractor returns finite scalar outputs such as fuel burn, range and
fuel margin. An optional convergence checker records mission convergence
separately from the metric values.

The evaluator intentionally does not run inside JAX tracing. RCAIDE mission
segments perform their own coupled state and propulsion solves. Use it to
compare a small set of trimmed candidates or validate a geometry before
attempting mission optimization.

The current sectioned morph model only represents VLM camber sheets. The
vehicle-builder callback must not simply assign those points to a native
RCAIDE wing and claim a complete mission model. It must construct physically
consistent full planform/section geometry, mass properties, propulsion
networks and control metadata for each design. Until that builder exists,
Mission evaluation is an explicit validation boundary, not a gradient path.
See docs/trim_coupled_optimization.md for a factory example and limitations.


## Unified RCAIDE mission optimization

JointDesignProblem provides a single design vector partitioned into geometry,
weight, CG, control and mission variables. It calls a complete mission
evaluator once per candidate and applies SLSQP constraints to the returned
mission metrics. Use it to optimize range or fuel burn while imposing inner-loop
force equilibrium, pitching-moment trim, static margin, CG drift, control
travel, MTOW, payload and remaining-fuel limits.

The native climb/cruise/descent mission closes force_x and force_z in every
flight segment through throttle and pitch angle. Geometry variables include
wing span/root-chord scales, sweep and twist increments, plus horizontal-tail
area scale for the 737 and transition hybrid. The transition case additionally
optimizes the 737-to-BWB planform interpolation fraction; MTOW and payload
limits are enforced through per-candidate mass margins rather than fixed
midpoint limits. Elevator deflection is an
outer design variable; the signed cruise pitching-moment coefficient is
constrained to zero. Thus the control command
and pitch trim are solved together in the outer optimization rather than
being checked only after a geometry optimization.

The first joint optimizer uses finite differences around RCAIDE mission
evaluations. The CG variable is a simplified payload loading-station shift
applied to cabin and cargo-bay component origins before RCAIDE rebuilds LOPA
and computes CG. Fuel CG follows the tank mass model; this is not yet a
passenger-by-passenger or fuel-transfer schedule. The baseline 737 and BWB
missions compute CG from RCAIDE component mass properties. The 50% transition model is
a documented screening hybrid, not a validated full BWB geometry.

See docs/mission_evaluation.md for mission output definitions, reference-case
construction, assumptions and execution commands.
