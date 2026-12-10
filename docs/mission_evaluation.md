# RCAIDE mission and trim integration

## Scope

The native mission bridge uses RCAIDE Sequential_Segments with a
standardized climb, cruise and descent profile. The pinned RCAIDE mission
framework provides the force-equilibrium solver, VLM aerodynamics, energy/fuel
integration, weight propagation and static-stability outputs.

Each flight segment solves axial and vertical force equilibrium using
throttle and pitch angle. Elevator deflection is a physical vehicle
control-surface value supplied by the outer design vector. Pitching moment is
intentionally not an inner mission residual: the signed VLM coefficient CM
from cruise is returned as an equality constraint. This partitions the
problem so that the optimizer, rather than a separate validation script,
chooses the elevator command that closes cruise pitch trim.

## Mission outputs

extract_sequential_mission_metrics aggregates mission-wide outputs, while
extract_cruise_mission_metrics remains available for cruise-only studies. The
sequential extractor returns:

- fuel burn, initial/landing mass, payload, operating-empty mass and MTOW;
- initial/final/mean CG and CG drift;
- neutral point and minimum static margin;
- signed/absolute pitching-moment coefficient;
- vertical and axial force-equilibrium residuals;
- elevator deflection and maximum absolute elevator travel;
- range and, when the vehicle exposes initial/max fuel, remaining-fuel margin.

sequential_mission_converged checks force residuals in climb, cruise and
descent. Cruise pitching-moment closure and mission-wide static margin are
separate optimization constraints.

## Reference layout cases

scripts/validate_layout_mission_cases.py evaluates the pinned 737 and BWB
reference vehicles plus a 50% transition screening hybrid under one common
cruise condition and payload. The transition hybrid is a complete native
RCAIDE Vehicle, but not a full BWB OML: it retains the 737 fuselage, engines,
landing gear, vertical tail, fuel tanks and control topology, interpolates
main-wing planform/reference area and principal mass limits toward the BWB
data, and reduces horizontal-tail area. Its joint optimization exposes the
planform interpolation fraction as a design variable.
It is useful for intermediate mission/weight/stability screening only.

The baseline case runner computes CG through RCAIDE's component mass-property
analysis. The joint optimizer varies a payload loading-station shift: cabin and
cargo-bay origins are shifted and the RCAIDE passenger accommodation layout is
rebuilt before component CG analysis. Fuel CG follows the tank mass model.
This is a coarse loading schedule and should be replaced by explicit passenger,
cargo and fuel loading stations for dispatch-level work.


## Baseline mission results

The native integration workflow ran the same climb/cruise/descent mission for
all three reference cases. These are unoptimized screening results, not
dispatch performance guarantees.

| Layout | Takeoff mass (kg) | Mission fuel burn (kg) | Integrated range (km) | CG drift (m) | Minimum static margin | Cruise \(C_M\) |
|---|---:|---:|---:|---:|---:|---:|
| 737 | 79,000.0 | 9,097.7 | 2,662.9 | +0.136 | 0.255 | +0.0971 |
| 50% transition | 84,767.5 | 10,637.9 | 2,662.9 | -0.231 | 0.222 | -0.0273 |
| BWB | 90,535.0 | 9,099.3 | 2,662.9 | +0.062 | -0.051 | +0.0615 |

Common conditions: 16,000 kg payload, 10,668 m cruise altitude, 230.412 m/s
true airspeed, 1,852 km cruise leg, 6 m/s climb rate and 5 m/s descent rate.
The reported integrated range includes the climb and descent legs; the cruise
leg itself is fixed at 1,852 km in this comparison. All three mission solvers
converged their axial and vertical force residuals.

The BWB baseline violates the 0.05 static-margin target, and all three
baselines have nonzero cruise pitching moment. Those are expected optimization
inputs, not evidence of a trimmed feasible design. The outer optimizer must
move the elevator command and payload loading station, and the transition
case may vary its layout fraction, to close these constraints.

## Unified design vector and constraints

JointDesignProblem accepts one ordered vector with categories:

    geometry: wing span/root-chord, sweep/twist, tail scale and transition layout fraction
    weight:   payload and structural/operating mass parameters
    cg:       CG or mass-distribution parameters
    control:  elevator/elevon/rudder commands or allocation parameters
    mission:  altitude, speed, range, reserve and mission-profile parameters

The objective and all constraints are read from one mission evaluation. The
included range-maximization example imposes:

    pitch_moment_coefficient = 0
    static_margin_min >= 0.05
    cg_x_drift_abs <= 0.50 m (screening limit)
    elevator_deflection_max <= physical travel limit
    mtow_margin >= 0
    payload_margin >= 0
    fuel_margin >= 0.15
    mission force residuals converged

The optimizer uses bounded SLSQP with finite differences around fresh native
RCAIDE missions. This is a correctness-first host-side baseline, not yet a
differentiable mission optimizer. The existing JAX implicit VLM trim path
remains the gradient-based aerodynamic layer; the next integration step is to
propagate a consistent full-vehicle geometry/mass/control update into the
RCAIDE mission derivative machinery.

## BWB multi-surface pitch-control handoff

The 737 and 50% transition screening vehicle continue to use the physical
horizontal-tail elevator as their longitudinal control variable. The BWB
Mission case now promotes three pitch-capable main-wing surfaces to separate
design variables: the inboard elevator, flap and outboard aileron.

For the BWB candidate only, the outboard aileron is copied into a RCAIDE
Elevon with synchronized duplicate-side deflection. The flap is already
symmetric and retains its native Flap type. The pinned RCAIDE surrogate
training and result conditions are keyed by component type, not physical tag;
converting both to Elevon would overwrite one derivative/condition channel.
The physical aileron tag is explicitly mapped to the native elevon condition
channel, and each fixed command is checked against every returned control
point. The optimizer then sets each physical surface command independently
in radians. The sequential metric extractor reports each surface's cruise
deflection and mission-wide absolute maximum, together with a combined
pitch-control maximum and RMS effort. Each surface and the combined mode are
screened against a 25-degree travel limit.

The native integration runner keeps neutral baseline cases and adds a BWB
nonzero command probe (elevator +2 deg, flap +1 deg, symmetric outboard
aileron -3 deg). It verifies each actual condition history, force convergence,
and a detectable aggregate CM change. This is not a per-actuator derivative
parity test.

## Mission-wide aerodynamic pitch moment screening

The range optimizer retains its signed cruise mean CM equality and adds
max(abs(CM)) <= 0.01 across all sampled climb/cruise/descent points, adjustable
using --max-mission-cm. Segment maxima are reported independently. This
prevents cancellation of positive and negative moments from being reported as
trim feasibility. The 0.01 limit is a provisional numerical screening target,
not a certification requirement or a total thrust-plus-aerodynamic moment
balance. Fixed commands may be insufficient; an infeasible result must be
reported honestly. The optional inner pitch-moment-trim mode instead solves
elevator deflection with throttle and pitch angle in every climb/cruise/descent
segment and constrains the actual mission moment_y residual. The morphed
Mission integration path now applies the endpoint control-displacement basis
during those inner trim and finite-difference calls. The standard Mission builder now installs a sequential warm-start adapter. Immediately before each downstream segment is solved, matching mission/network unknowns are initialized from the previous segment's converged final control point and clipped to the target segment's bounds. The hand-off is recorded on mission.cross_layout_feedback_records. This improves solver initialization but does not impose exact command continuity or actuator slew-rate limits. The CLI uses a provisional 0.001 absolute finite-difference step in
scaled coordinates to reduce solver-noise effects; a step-size convergence
study is still needed.

This is a nonlinear mission-level control parameterization, not a claim that
the local VLM control-allocation weights are universally optimal at every
mission condition. The VLM-derived allocator remains the initial local
effectiveness model; a subsequent step should re-identify or constrain the
allocation across Mach, lift coefficient, CG and morph fraction, then replace
the common screening travel limit with verified actuator limits.

## Whole-vehicle morph geometry inside native RCAIDE Mission

The project now exposes `install_morphed_vlm_on_mission` through
`cross_layout_morphing.adapters`. For each Mission segment it builds the
fixed-shape sectioned VLM distribution from the canonical 737-to-BWB topology
morph, expands patch lifecycle weights into panel activation, and installs
that distribution before RCAIDE allocates aerodynamic operating conditions.
The native no-surrogate RCAIDE aerodynamic evaluator is retained; its VLM call
is bound to the activation-aware native solver with the morphed distribution.
Surrogates are disabled because a surrogate trained on the unmorphed carrier
vehicle is not valid for the changed lattice.

The adapter also redirects RCAIDE's native neutral-point calculation to the
same morphed lifting surfaces. When RCAIDE's NACA fuselage correction is
enabled, the stability lattice excludes fuselage lifting-plane patches and
retains the native fuselage correction. The stability calculation therefore
uses morphed wing/tail geometry, rather than silently reporting the carrier
vehicle's original neutral point.

### Control-surface deflection on the morphed lattice

A MorphedControlSurfaceMode pairs a physical source/target control channel
with its endpoint displacement basis. On the primary native VLM call, the
adapter reads the segment-assigned command from Mission conditions. On
RCAIDE's synthetic finite-difference calls, it reads the temporarily perturbed
carrier Vehicle control surface. Both paths rebuild the sectioned distribution
as

    X_morphed(alpha, delta) = X_morphed(alpha, 0)
                              + delta * ((1-alpha) B_source + alpha B_target)

The current Mission optimizer supplies elevator, flap and aileron modes. At
the BWB endpoint the aileron channel is read from the synchronized Elevon
condition channel; at the 737 and intermediate 737-based carrier it is read
from the conventional aileron channel. Because RCAIDE's no-surrogate evaluator
perturbs each physical control surface to estimate derivatives, those probes
also change the morphed lattice. Mission solver controls such as elevator are read as full control-point histories. When those values differ, the adapter builds case-dependent morphed VLM lattice rows and disables the pinned solver's shared influence-matrix shortcut for that evaluation. Fixed Config commands for non-solver surfaces such as flap and aileron remain segment-level unless explicitly represented as solver unknowns.

These are endpoint finite-difference displacement bases, linearized about the
zero-deflection reference geometry. They are suitable for small perturbations
and integration testing, but they are not an exact finite-angle hinge-rotation
model. Large deflections, hinge gaps, surface thickness, and control-surface
topology changes still require a full-thickness OML treatment.

This is a controlled integration boundary, not a full morphing Vehicle:
the carrier Vehicle still provides mass properties and inertia, propulsion,
fuel tanks, reference dimensions, parasite-drag geometry and the fuselage
correction. The intermediate carrier remains the documented 737-based
screening hybrid. The adapter does not yet morph full-thickness OML, structure,
propulsion, fuel capacity or passenger/cargo volume. It requires RCAIDE's
body-frame VLM matrix (the VORLAX matrix option is not supported for
activation-aware partial panels).

Run the three-fraction native integration check:

    python scripts/validate_morphed_geometry_mission.py

The report includes the actual number of morphed aerodynamic and stability VLM
calls, panel activation weights and mission metrics for morph fractions 0,
0.5 and 1. The joint optimizer also attaches the same morph adapter to each
fresh candidate Mission and rebuilds the endpoint geometry/control bases from
the candidate planform variables. 737 and BWB use fixed endpoint fractions;
the transition optimization uses its layout fraction as a design variable.
A successful force- and pitch-moment-trim Mission is an integration
check, not proof of a globally feasible or optimized aircraft.

## Running

    python scripts/validate_layout_mission_cases.py
    python scripts/optimize_joint_mission_case.py --layout 737 --max-iterations 8
    python scripts/optimize_joint_mission_case.py --layout transition --max-iterations 8
    python scripts/optimize_joint_mission_case.py --layout bwb --max-iterations 8

The current profile includes climb, cruise and descent but excludes takeoff
ground run, landing roll, approach, alternate and dispatch-reserve segments.
Do not interpret its fuel burn as a complete dispatch fuel requirement.


## Per-control-point Mission trim diagnostics

Use `diagnose_mission_trim` after a native RCAIDE Mission evaluation to retain
a segment-by-segment record of the solver convergence flags, maximum and RMS
residuals, control histories, actuator-bound hits and actual bound violations.
The default residual set follows each segment's enabled `flight_dynamics`
flags; pass explicit tolerances to require a particular equation, for example
`force_x`, `force_z` and `moment_y` for longitudinal trim.

The check uses the complete residual history rather than a mean residual, so
one poorly balanced control point cannot be hidden by otherwise converged
nodes. A command exactly at a declared actuator bound is reported as
saturation, while a command outside the bound fails the diagnostic. Solver
convergence and physical residual closure are reported separately and both
are required by default.

RCAIDE's force and moment residuals are normalized by mass and the relevant
principal moment of inertia. The supplied tolerances therefore apply to the
normalized acceleration residuals, not directly to force in newtons or moment
in newton-metres.


## Layout-dependent native mass properties

The optional layout_mass_properties argument to build_vehicle_analyses installs
a layout-specific operating-empty-weight model on a fresh RCAIDE Vehicle. The
model is built from endpoint component inventories after native geometry and
weight buildup, then interpolated using explicit component correspondences.
Matching component paths are paired automatically; renamed, split or merged
components require an explicit MassElementCorrespondence. Unmapped components
are rejected by default.

The installer replaces selected native component masses with inert RCAIDE
Systems mass elements. Payload and propellant components listed in
preserve_component_paths remain native, so RCAIDE can recompute CG and inertia
as fuel burns. The supplied model bypasses the empirical FLOPS OEW buildup but
keeps native CG and inertia calculation enabled.

This is a mass-inventory interpolation framework, not a validated 737/BWB
structural mass model. Component correspondence, endpoint mass buildup,
preserved payload/fuel paths and intermediate structural load paths still
require engineering review. Do not use lifecycle mass fading as a substitute
for a structural design model.
