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

The native RCAIDE Mission bridge now injects the whole-vehicle morphed lattice
into aerodynamic and neutral-point calculations. Endpoint finite-difference
control-surface bases are also applied on every native VLM call, so the native
Mission's elevator trim and control-derivative perturbations affect the same
morphed geometry. The SLSQP mission optimizer rebuilds the endpoint pair and
control bases from each candidate planform and evaluates mass/CG, propulsion,
fuel, controls and static margin from the same candidate Mission.

This is still a hybrid coupling boundary rather than a complete morphing
aircraft model: the carrier Vehicle supplies component mass properties,
propulsion, fuel tanks, parasite drag and fuselage correction. The control
displacement is a local linearization, and the aerodynamic geometry remains a
camber-sheet model. Full-thickness OML, structural mass, propulsion/fuel-tank
topology, cabin/cargo volume, and exact finite-angle hinge kinematics remain
required before interpreting the optimization as a validated aircraft design.
