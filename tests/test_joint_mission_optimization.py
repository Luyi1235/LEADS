from types import SimpleNamespace

import numpy as np
import pytest

from cross_layout_morphing.joint_optimization import (
    DesignVariable,
    JointDesignProblem,
    OutputConstraint,
)
from cross_layout_morphing.mission import MissionEvaluation
from cross_layout_morphing.rcaide_mission import (
    cruise_mission_converged,
    extract_cruise_mission_metrics,
    configure_symmetric_elevons,
    extract_sequential_mission_metrics,
    sequential_mission_converged,
    set_control_surface_deflection,
    set_control_surface_deflections,
    shift_payload_loading_stations,
)
from cross_layout_morphing.reference_cases.mission_transition import (
    build_planform_transition_vehicle,
)


class FakeMissionEvaluator:
    def __init__(self, *, converged=True):
        self.calls = 0
        self.converged = converged

    def evaluate(self, vector):
        self.calls += 1
        x = float(np.asarray(vector)[0])
        return MissionEvaluation(
            design=np.asarray(vector),
            metrics={
                "fuel_burn": 1000.0 + 100.0 * (x - 0.35) ** 2,
                "pitch_moment_coefficient": x - 0.35,
                "lift_trim_residual": 0.0,
                "static_margin_min": 0.08,
                "elevator_deflection_max": abs(x) * 0.1,
                "takeoff_mass": 70000.0,
            },
            converged=self.converged,
            mission_result=object(),
        )


def make_problem(evaluator=None):
    evaluator = evaluator or FakeMissionEvaluator()
    return JointDesignProblem(
        evaluator,
        [DesignVariable("elevator_command", "control", 0.1, -0.5, 0.5, 0.5)],
        objective="fuel_burn",
        constraints=[
            OutputConstraint("pitch_moment_coefficient", "=", 0.0, 0.1),
            OutputConstraint("lift_trim_residual", "=", 0.0, 1.0),
            OutputConstraint("static_margin_min", ">", 0.05, 0.05),
            OutputConstraint("elevator_deflection_max", "<", 0.05, 0.05),
            OutputConstraint("takeoff_mass", "<", 79000.0, 79000.0),
        ],
    )


def test_design_variable_validates_bounds_scale_and_category():
    with pytest.raises(ValueError, match="outside bounds"):
        DesignVariable("bad", "geometry", 2.0, 0.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="scale must be positive"):
        DesignVariable("bad", "cg", 0.0, -1.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="category"):
        DesignVariable("bad", "other", 0.0, -1.0, 1.0, 1.0)


def test_joint_problem_partitions_unified_design_categories():
    evaluator = FakeMissionEvaluator()
    problem = JointDesignProblem(
        evaluator,
        [
            DesignVariable("span_scale", "geometry", 1.0, 0.9, 1.1, 1.0),
            DesignVariable("payload", "weight", 15000.0, 10000.0, 20000.0, 15000.0),
            DesignVariable("cg_x", "cg", 21.0, 18.0, 24.0, 21.0),
            DesignVariable("elevator", "control", 0.0, -0.4, 0.4, 0.4),
            DesignVariable("cruise_altitude", "mission", 10668.0, 9000.0, 12000.0, 10000.0),
        ],
        objective="fuel_burn",
    )
    assert problem.category_indices["geometry"] == (0,)
    assert problem.category_indices["weight"] == (1,)
    assert problem.category_indices["cg"] == (2,)
    assert problem.category_indices["control"] == (3,)
    assert problem.category_indices["mission"] == (4,)


def test_joint_problem_caches_complete_mission_evaluations():
    evaluator = FakeMissionEvaluator()
    problem = make_problem(evaluator)
    first = problem.evaluate([0.2])
    second = problem.evaluate([0.2])
    assert first is second
    assert evaluator.calls == 1
    assert first.design["elevator_command"] == pytest.approx(0.2)


def test_joint_problem_uses_physical_constraint_senses_and_scales():
    problem = make_problem()
    evaluation = problem.evaluate([0.35])
    residuals = problem.constraint_residuals(evaluation)
    assert residuals["pitch_moment_coefficient"] == pytest.approx(0.0)
    assert residuals["static_margin_min"] == pytest.approx(0.6)
    assert residuals["elevator_deflection_max"] == pytest.approx(0.3)
    assert residuals["takeoff_mass"] == pytest.approx(9000.0 / 79000.0)
    assert problem.is_feasible(evaluation)


def test_joint_problem_reports_mission_nonconvergence_as_infeasible():
    problem = make_problem(FakeMissionEvaluator(converged=False))
    evaluation = problem.evaluate([0.35])
    assert not problem.is_feasible(evaluation)


def test_joint_problem_rejects_missing_required_mission_metrics():
    class IncompleteEvaluator:
        def evaluate(self, vector):
            return SimpleNamespace(metrics={"fuel_burn": 1.0}, converged=True)

    problem = JointDesignProblem(
        IncompleteEvaluator(),
        [DesignVariable("x", "geometry", 0.0, -1.0, 1.0, 1.0)],
        constraints=[OutputConstraint("pitch_moment_coefficient", "=", 0.0)],
    )
    with pytest.raises(KeyError, match="omitted required outputs"):
        problem.evaluate([0.0])


def test_joint_problem_optimizer_closes_pitch_moment_constraint():
    scipy = pytest.importorskip("scipy")
    del scipy
    problem = JointDesignProblem(
        FakeMissionEvaluator(),
        [DesignVariable("elevator_command", "control", 0.1, -0.5, 0.5, 0.5)],
        objective="fuel_burn",
        constraints=[
            OutputConstraint("pitch_moment_coefficient", "=", 0.0, 0.1),
            OutputConstraint("static_margin_min", ">", 0.05, 0.05),
            OutputConstraint("elevator_deflection_max", "<", 0.05, 0.05),
            OutputConstraint("takeoff_mass", "<", 79000.0, 79000.0),
        ],
    )
    result = problem.optimize(max_iterations=40, tolerance=1.0e-8)
    assert result.success
    assert result.design["elevator_command"] == pytest.approx(0.35, abs=2.0e-4)
    assert abs(result.constraint_residuals["pitch_moment_coefficient"]) < 2.0e-3


def test_joint_optimizer_rejects_more_equalities_than_design_variables():
    problem = make_problem()
    with pytest.raises(ValueError, match="more independent equality constraints"):
        problem.optimize(max_iterations=2)


def test_symmetric_elevon_configuration_preserves_surface_geometry_and_sign():
    class FakeElevon:
        pass

    flap = SimpleNamespace(
        tag="flap",
        deflection=0.0,
        span_fraction_start=0.2,
        span_fraction_end=0.7,
        chord_fraction=0.25,
        configuration_type="double_slotted",
    )
    aileron = SimpleNamespace(
        tag="aileron",
        deflection=0.0,
        span_fraction_start=0.7,
        span_fraction_end=0.95,
        chord_fraction=0.18,
        sign_duplicate=-1.0,
    )
    controls = {"flap": flap, "aileron": aileron}
    wing = SimpleNamespace(tag="main_wing", control_surfaces=controls)
    vehicle = SimpleNamespace(wings=[wing])

    converted = configure_symmetric_elevons(
        vehicle,
        surface_tags=("flap", "aileron"),
        elevon_factory=FakeElevon,
    )

    assert converted == ("flap", "aileron")
    assert isinstance(controls["flap"], FakeElevon)
    assert isinstance(controls["aileron"], FakeElevon)
    assert controls["flap"].span_fraction_start == pytest.approx(0.2)
    assert controls["aileron"].span_fraction_end == pytest.approx(0.95)
    assert controls["flap"].sign_duplicate == pytest.approx(1.0)
    assert controls["aileron"].sign_duplicate == pytest.approx(1.0)
    assert controls["flap"].secondary_deflection == pytest.approx(0.0)
    assert controls["aileron"].secondary_deflection == pytest.approx(0.0)


def test_control_surface_command_mapping_updates_multiple_surfaces():
    elevator = SimpleNamespace(tag="elevator", deflection=0.0)
    flap = SimpleNamespace(tag="flap", deflection=0.0)
    wing = SimpleNamespace(
        tag="main_wing",
        control_surfaces={"elevator": elevator, "flap": flap},
    )
    vehicle = SimpleNamespace(wings={"main_wing": wing})
    set_control_surface_deflections(
        vehicle,
        {"elevator": 0.1, "flap": -0.05},
        wing_tag="main_wing",
    )
    assert elevator.deflection == pytest.approx(0.1)
    assert flap.deflection == pytest.approx(-0.05)


def test_control_surface_deflection_updates_exact_physical_surface():
    surface = SimpleNamespace(tag="elevator", deflection=0.0)
    wing = SimpleNamespace(tag="horizontal_stabilizer", control_surfaces=[surface])
    vehicle = SimpleNamespace(wings=[wing])
    set_control_surface_deflection(
        vehicle,
        wing_tag="horizontal_stabilizer",
        surface_tag="elevator",
        deflection_radians=np.deg2rad(5.0),
    )
    assert surface.deflection == pytest.approx(np.deg2rad(5.0))
    with pytest.raises(ValueError, match="found 0"):
        set_control_surface_deflection(
            vehicle,
            wing_tag="main_wing",
            surface_tag="elevator",
            deflection_radians=0.0,
        )


def _fake_cruise_result():
    segment = SimpleNamespace(
        conditions=SimpleNamespace(
            weights=SimpleNamespace(
                vehicle=SimpleNamespace(
                    mass=np.asarray([[70000.0], [69990.0], [69980.0]]),
                    global_center_of_gravity=np.asarray([
                        [20.0, 0.0, 0.0],
                        [20.1, 0.0, 0.0],
                        [20.2, 0.0, 0.0],
                    ]),
                )
            ),
            static_stability=SimpleNamespace(
                static_margin=np.asarray([[0.08], [0.075], [0.07]]),
                neutral_point=np.asarray([[22.0], [22.0], [22.0]]),
                coefficients=SimpleNamespace(M=np.asarray([[0.01], [0.02], [0.03]])),
            ),
            control_surfaces=SimpleNamespace(
                elevator=SimpleNamespace(deflection=np.asarray([[0.05], [0.05], [0.05]]))
            ),
            frames=SimpleNamespace(
                inertial=SimpleNamespace(aircraft_range=np.asarray([[0.0], [500000.0], [1000000.0]]))
            ),
        ),
        state=SimpleNamespace(
            residuals=SimpleNamespace(
                mission=SimpleNamespace(
                    force_x=np.asarray([[1.0e-8], [-1.0e-8], [0.0]]),
                    force_z=np.asarray([[2.0e-8], [0.0], [-2.0e-8]]),
                )
            )
        ),
    )
    return SimpleNamespace(segments={"cruise": segment})


def test_cruise_metrics_expose_trim_control_mass_cg_and_stability():
    vehicle = SimpleNamespace(
        mass_properties=SimpleNamespace(
            payload=15000.0,
            operating_empty=40000.0,
            max_takeoff=79000.0,
            max_payload=21000.0,
            max_fuel=26000.0,
            fuel=13000.0,
        )
    )
    metrics = extract_cruise_mission_metrics(_fake_cruise_result(), vehicle)
    assert metrics["fuel_burn"] == pytest.approx(20.0)
    assert metrics["pitch_moment_coefficient"] == pytest.approx(0.02)
    assert metrics["static_margin_min"] == pytest.approx(0.07)
    assert metrics["elevator_deflection_max"] == pytest.approx(0.05)
    assert metrics["cg_x_drift"] == pytest.approx(0.2)
    assert metrics["fuel_margin"] == pytest.approx((13000.0 - 20.0) / 26000.0)


def test_cruise_mission_convergence_checks_force_residuals():
    assert cruise_mission_converged(_fake_cruise_result(), residual_tolerance=1.0e-6)
    result = _fake_cruise_result()
    result.segments["cruise"].state.residuals.mission.force_z[1, 0] = 1.0
    assert not cruise_mission_converged(result, residual_tolerance=1.0e-6)


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.1, np.nan])
def test_transition_vehicle_requires_an_interior_layout_fraction(fraction):
    with pytest.raises(ValueError, match="fraction"):
        build_planform_transition_vehicle(None, None, fraction=fraction)


def _fake_segment_with_mass_and_range(
    mass, cg_x, aircraft_range, cm, static_margin, control_surface_deflections=None
):
    result = _fake_cruise_result()
    segment = result.segments["cruise"]
    if control_surface_deflections:
        controls = {
            "elevator": SimpleNamespace(
                deflection=np.asarray([[0.05], [0.05], [0.05]])
            )
        }
        for tag, values in control_surface_deflections.items():
            array = np.asarray(values, dtype=float)
            if array.shape == (3,):
                array = array.reshape(3, 1)
            controls[tag] = SimpleNamespace(deflection=array)
        segment.conditions.control_surfaces = SimpleNamespace(**controls)
    segment.conditions.weights.vehicle.mass = np.asarray(
        [[mass], [mass - 5.0], [mass - 10.0]]
    )
    segment.conditions.weights.vehicle.global_center_of_gravity = np.asarray(
        [[cg_x, 0.0, 0.0], [cg_x + 0.05, 0.0, 0.0], [cg_x + 0.1, 0.0, 0.0]]
    )
    segment.conditions.frames.inertial.aircraft_range = np.asarray(
        [[aircraft_range - 200000.0], [aircraft_range - 100000.0], [aircraft_range]]
    )
    segment.conditions.static_stability.coefficients.M = np.asarray(
        [[cm - 0.01], [cm], [cm + 0.01]]
    )
    segment.conditions.static_stability.static_margin = np.asarray(
        [[static_margin + 0.01], [static_margin], [static_margin + 0.005]]
    )
    return segment


def test_sequential_mission_metrics_aggregate_climb_cruise_descent():
    result = SimpleNamespace(segments={
        "climb": _fake_segment_with_mass_and_range(
            70000.0, 20.0, 200000.0, 0.015, 0.07
        ),
        "cruise": _fake_segment_with_mass_and_range(
            69990.0, 20.2, 1200000.0, 0.02, 0.06
        ),
        "descent": _fake_segment_with_mass_and_range(
            69970.0, 20.3, 1400000.0, 0.03, 0.065
        ),
    })
    vehicle = SimpleNamespace(
        mass_properties=SimpleNamespace(
            payload=15000.0,
            operating_empty=40000.0,
            max_takeoff=79000.0,
            max_payload=21000.0,
            max_fuel=26000.0,
            fuel=13000.0,
        )
    )
    metrics = extract_sequential_mission_metrics(result, vehicle)
    assert metrics["fuel_burn"] == pytest.approx(40.0)
    assert metrics["range"] == pytest.approx(1400000.0)
    assert metrics["pitch_moment_coefficient"] == pytest.approx(0.02)
    assert metrics["static_margin_min"] == pytest.approx(0.06)
    assert metrics["cg_x_drift"] == pytest.approx(0.4)
    assert metrics["cg_x_drift_abs"] == pytest.approx(0.4)
    assert metrics["elevator_deflection_max"] == pytest.approx(0.05)
    assert metrics["fuel_margin"] == pytest.approx((13000.0 - 40.0) / 26000.0)
    assert metrics["mtow_margin"] == pytest.approx(9000.0)
    assert metrics["payload_margin"] == pytest.approx(6000.0)


def test_sequential_metrics_include_independent_bwb_pitch_control_surfaces():
    result = SimpleNamespace(segments={
        "climb": _fake_segment_with_mass_and_range(
            70000.0, 20.0, 200000.0, 0.015, 0.07,
            control_surface_deflections={
                "flap": [0.20, 0.18, 0.16],
                "aileron": [-0.08, -0.07, -0.06],
            },
        ),
        "cruise": _fake_segment_with_mass_and_range(
            69990.0, 20.2, 1200000.0, 0.02, 0.06,
            control_surface_deflections={
                "flap": [0.10, 0.10, 0.10],
                "aileron": [-0.04, -0.04, -0.04],
            },
        ),
        "descent": _fake_segment_with_mass_and_range(
            69970.0, 20.3, 1400000.0, 0.03, 0.065,
            control_surface_deflections={
                "flap": [0.15, 0.12, 0.10],
                "aileron": [-0.06, -0.05, -0.04],
            },
        ),
    })
    vehicle = SimpleNamespace(
        mass_properties=SimpleNamespace(
            payload=15000.0,
            operating_empty=40000.0,
            max_takeoff=79000.0,
            max_payload=21000.0,
            max_fuel=26000.0,
            fuel=13000.0,
        )
    )
    metrics = extract_sequential_mission_metrics(
        result,
        vehicle,
        control_surface_tags=("elevator", "flap", "aileron"),
    )
    assert metrics["flap_deflection_rad"] == pytest.approx(0.10)
    assert metrics["flap_deflection_max"] == pytest.approx(0.20)
    assert metrics["aileron_deflection_rad"] == pytest.approx(-0.04)
    assert metrics["aileron_deflection_max"] == pytest.approx(0.08)
    assert metrics["elevator_deflection_max"] == pytest.approx(0.05)
    assert metrics["pitch_control_deflection_max"] == pytest.approx(0.20)
    assert metrics["pitch_control_deflection_rms"] > 0.0


def test_sequential_mission_convergence_requires_all_flight_segments():
    result = SimpleNamespace(segments={
        "climb": _fake_cruise_result().segments["cruise"],
        "cruise": _fake_cruise_result().segments["cruise"],
        "descent": _fake_cruise_result().segments["cruise"],
    })
    assert sequential_mission_converged(result, residual_tolerance=1.0e-6)
    result.segments["descent"].state.residuals.mission.force_x[0, 0] = 1.0
    assert not sequential_mission_converged(result, residual_tolerance=1.0e-6)



def test_payload_loading_station_shift_updates_cabin_and_cargo_origins():
    cabin = SimpleNamespace(tag="main_cabin", origin=[[6.5, 0.0, 0.0]])
    cargo = SimpleNamespace(tag="forward_cargo", origin=[[4.0, 0.0, -1.0]])
    fuselage = SimpleNamespace(
        tag="fuselage",
        cabins=[cabin],
        layout_of_passenger_accommodations=object(),
    )
    vehicle = SimpleNamespace(
        fuselages=[fuselage],
        wings=[],
        cargo_bays=[cargo],
    )
    rebuilt = []

    def rebuild(parent):
        rebuilt.append(parent)
        parent.layout_of_passenger_accommodations = object()

    moved = shift_payload_loading_stations(vehicle, -0.75, layout_rebuilder=rebuild)
    assert moved == ("fuselage.main_cabin", "cargo_bays.forward_cargo")
    assert cabin.origin[0][0] == pytest.approx(5.75)
    assert cargo.origin[0][0] == pytest.approx(3.25)
    assert rebuilt == [fuselage]


def test_payload_loading_station_shift_rejects_missing_payload_components():
    with pytest.raises(ValueError, match="no cabin or cargo-bay"):
        shift_payload_loading_stations(
            SimpleNamespace(fuselages=[], wings=[], cargo_bays=[]),
            0.0,
            layout_rebuilder=lambda parent: None,
        )


def test_payload_loading_station_shift_rejects_nonfinite_shift():
    with pytest.raises(ValueError, match="shift_m must be finite"):
        shift_payload_loading_stations(
            SimpleNamespace(fuselages=[], wings=[], cargo_bays=[]),
            np.nan,
            layout_rebuilder=lambda parent: None,
        )


def test_native_condition_alias_and_nonzero_command_validation():
    result = SimpleNamespace(segments={
        tag: _fake_cruise_result().segments["cruise"]
        for tag in ("climb", "cruise", "descent")
    })
    commands = {"elevator": 0.05, "flap": 0.02, "aileron": -0.03}
    for segment in result.segments.values():
        controls = segment.conditions.control_surfaces
        controls.flap = SimpleNamespace(deflection=np.full((3, 1), 0.02))
        controls.elevon = SimpleNamespace(deflection=np.full((3, 1), -0.03))
        controls.aileron = SimpleNamespace(deflection=np.zeros((3, 1)))
    result.segments["climb"].conditions.static_stability.coefficients.M = np.array(
        [[-0.1], [0.0], [0.1]]
    )
    vehicle = SimpleNamespace(mass_properties=SimpleNamespace())
    kwargs = dict(control_surface_tags=tuple(commands),
                  control_condition_names={"aileron": "elevon"},
                  expected_control_commands=commands)
    metrics = extract_sequential_mission_metrics(result, vehicle, **kwargs)
    assert metrics["aileron_deflection_rad"] == pytest.approx(-0.03)
    assert metrics["climb_pitch_moment_coefficient_abs_max"] == pytest.approx(0.1)
    assert metrics["pitch_moment_coefficient_mission_abs_max"] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="command mismatch"):
        extract_sequential_mission_metrics(
            result, vehicle, **{**kwargs, "control_condition_names": {}}
        )
    with pytest.raises(ValueError, match="distinct native"):
        extract_sequential_mission_metrics(
            result, vehicle, **{**kwargs, "control_condition_names": {
                "flap": "elevon", "aileron": "elevon"
            }}
        )


def test_mission_pointwise_moment_bound_rejects_cancelled_mean():
    class Evaluator:
        def evaluate(self, vector):
            return MissionEvaluation(
                design=vector, metrics={"range": 100.0,
                    "pitch_moment_coefficient": 0.0,
                    "pitch_moment_coefficient_mission_abs_max": 0.1},
                converged=True, mission_result=None)
    problem = JointDesignProblem(
        Evaluator(), [DesignVariable("x", "geometry", 0.0, -1.0, 1.0, 1.0)],
        objective="range",
        constraints=[
            OutputConstraint("pitch_moment_coefficient", "=", 0.0),
            OutputConstraint("pitch_moment_coefficient_mission_abs_max", "<", 0.01, 0.01),
        ],
    )
    assert not problem.is_feasible(problem.evaluate([0.0]))
