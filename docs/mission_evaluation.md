# RCAIDE Mission candidate evaluation

## Purpose and scope

RCAIDE's Sequential_Segments mission is a host-side analysis that couples
segment state, aerodynamics, propulsion, weights and energy. This project now
provides RCAIDEMissionEvaluator to run one fresh sequential mission for each
candidate and extract finite scalar metrics.

The evaluator is deliberately factory-based. The current cross-layout geometry
is a sectioned VLM camber-sheet representation, not a full-thickness outer
mold line. It is therefore not safe to assign its points directly to a native
RCAIDE vehicle and infer a valid fuel-burn or range result.

## Factory contract

- vehicle_builder(design) creates a fresh native RCAIDE vehicle for the design.
- analyses_builder(vehicle, design) creates the native vehicle analysis stack.
- mission_builder(vehicle, analyses, design) creates one
  RCAIDE.Framework.Mission.Sequential_Segments mission with segment analyses
  attached.
- metrics_extractor(mission_result, vehicle, design) returns a non-empty
  mapping of finite scalar metrics.
- convergence_checker(mission_result) is optional and returns a boolean.

The evaluator calls mission.evaluate() and uses the returned object (or the
mutated mission if evaluate returns None). It does not reuse the vehicle,
analysis or mission object across candidates. evaluate_many processes
candidates sequentially to avoid accidental shared mutable RCAIDE state.

## Example using RCAIDE's standard mission outputs

The pinned RCAIDE fuel-burn optimization tutorial extracts mission outputs
from segment results. A project-specific builder can use the same pattern:

    def extract_metrics(mission_result, vehicle, design):
        segments = mission_result.segments
        vehicle = segments.takeoff_ground_run.analyses.vehicle
        fuel_burn = (
            segments.takeoff_ground_run.conditions.weights.vehicle.mass[0, 0]
            - segments.landing_roll.conditions.weights.vehicle.mass[-1, 0]
        )
        max_fuel = vehicle.mass_properties.max_fuel
        return {
            "fuel_burn": fuel_burn,
            "fuel_margin": (max_fuel - fuel_burn) / max_fuel,
            "range": (
                segments.landing_roll.conditions.frames.inertial.aircraft_range[-1, 0]
            ),
        }

    evaluator = RCAIDEMissionEvaluator(
        vehicle_builder=build_native_vehicle_for_design,
        analyses_builder=build_vehicle_analyses,
        mission_builder=build_sequential_mission,
        metrics_extractor=extract_metrics,
    )
    candidate_metrics = evaluator.evaluate(trimmed_candidate.design)

The builder functions are project-specific and must update the complete
vehicle, not just the VLM lattice.

## Differentiability boundary

This evaluator is intentionally not JAX differentiable. It is suitable for
candidate validation, model comparison and a derivative-free mission outer
loop. RCAIDE also has a native Design_Problem/solve_design_problem route that
can differentiate mission outputs for supported vehicle design variables.
Using that route for cross-layout optimization requires a differentiable
full-vehicle geometry update and consistent mass/propulsion/control updates;
those are not yet supplied by the current camber-sheet morph model.

Mission fuel burn, range and reserve constraints must not be inferred from
the current subsonic VLM induced-drag objective. Keep the two analyses
separate until the full-vehicle bridge has been validated.
