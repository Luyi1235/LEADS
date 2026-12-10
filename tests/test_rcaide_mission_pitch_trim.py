
from types import SimpleNamespace

import numpy as np
import pytest

from cross_layout_morphing.rcaide_mission import (
    _configure_force_trim_segment,
    cruise_mission_converged,
    sequential_mission_converged,
)


def _fake_segment():
    def control():
        return SimpleNamespace(
            active=False,
            assigned_propulsors=None,
            initial_guess_values=None,
            bounds=None,
        )

    return SimpleNamespace(
        analyses=[],
        flight_dynamics=SimpleNamespace(force_x=False, force_z=False, moment_y=False),
        assigned_control_variables=SimpleNamespace(
            throttle=control(),
            pitch_angle=control(),
            elevator_deflection=control(),
        ),
    )


def _fake_vehicle():
    return SimpleNamespace(
        networks=[SimpleNamespace(propulsors=[SimpleNamespace(tag="engine")])]
    )


def test_force_trim_segment_can_close_pitch_moment_with_bounded_elevator():
    segment = _fake_segment()
    _configure_force_trim_segment(
        segment,
        analyses=["aero"],
        vehicle=_fake_vehicle(),
        pitch_moment_trim=True,
        elevator_trim_guess_degrees=2.0,
        elevator_trim_bounds_degrees=(-15.0, 20.0),
    )
    assert segment.flight_dynamics.force_x
    assert segment.flight_dynamics.force_z
    assert segment.flight_dynamics.moment_y
    assert segment.assigned_control_variables.elevator_deflection.active
    np.testing.assert_allclose(
        segment.assigned_control_variables.elevator_deflection.initial_guess_values,
        [[np.deg2rad(2.0)]],
    )
    np.testing.assert_allclose(
        segment.assigned_control_variables.elevator_deflection.bounds,
        [[np.deg2rad(-15.0), np.deg2rad(20.0)]],
    )


def test_fixed_control_mode_keeps_pitch_moment_residual_disabled():
    segment = _fake_segment()
    _configure_force_trim_segment(segment, ["aero"], _fake_vehicle())
    assert not segment.flight_dynamics.moment_y
    assert not segment.assigned_control_variables.elevator_deflection.active


def test_segment_convergence_can_require_pitch_moment_residual():
    def segment(moment):
        return SimpleNamespace(
            state=SimpleNamespace(
                residuals=SimpleNamespace(
                    mission=SimpleNamespace(
                        force_x=np.array([[1.0e-7], [2.0e-7]]),
                        force_z=np.array([[1.0e-7], [2.0e-7]]),
                        moment_y=np.asarray(moment, dtype=float).reshape(-1, 1),
                    )
                )
            )
        )

    result = SimpleNamespace(segments={
        "climb": segment([1.0e-7, 2.0e-7]),
        "cruise": segment([2.0e-7, 1.0e-7]),
        "descent": segment([1.0e-7, 1.0e-7]),
    })
    assert sequential_mission_converged(result, require_pitch_moment_trim=True)
    result.segments["cruise"].state.residuals.mission.moment_y[0, 0] = 2.0e-3
    assert not sequential_mission_converged(result, require_pitch_moment_trim=True)
    assert cruise_mission_converged(result, segment_tag="climb")
    assert not cruise_mission_converged(
        result, segment_tag="cruise", require_pitch_moment_trim=True
    )


def test_pitch_trim_bounds_and_guess_are_validated():
    with pytest.raises(ValueError, match="inside"):
        _configure_force_trim_segment(
            _fake_segment(), [], _fake_vehicle(),
            pitch_moment_trim=True,
            elevator_trim_guess_degrees=30.0,
        )

    
def test_vlm_control_flags_are_enabled_from_upstream_registry_rows():
    from cross_layout_morphing.rcaide_mission import _enable_vlm_control_surface_flags

    class Wing:
        def __init__(self, surfaces):
            self.control_surfaces = surfaces

    class Vehicle:
        wings = [
            Wing(["elevator", "flap", "elevon"]),
            Wing(["ruddervator"]),
        ]

    class Aerodynamics:
        elevator_flag = False
        flap_flag = False
        elevon_flag = False
        ruddervator_flag = False
        aileron_flag = False

    registry = {
        "elevator": [("e", "elevator", "elevator", "elevator_flag", "deflection")],
        "flap": [("f", "flap", "flap", "flap_flag", "deflection")],
        "elevon": [
            ("pe", "elevon", "elevator", "elevon_flag", "deflection"),
            ("se", "elevon", "aileron", "elevon_flag", "secondary_deflection"),
        ],
        "ruddervator": [
            ("pr", "ruddervator", "elevator", "ruddervator_flag", "deflection"),
            ("sr", "ruddervator", "rudder", "ruddervator_flag", "secondary_deflection"),
        ],
    }
    # Include the additional flags expected by the registry rows.
    Aerodynamics.flap_flag = False
    Aerodynamics.ruddervator_flag = False
    enabled = _enable_vlm_control_surface_flags(
        Aerodynamics(),
        Vehicle(),
        surface_lookup=lambda surface: registry[surface],
    )
    assert enabled == ("elevon_flag", "elevator_flag", "flap_flag", "ruddervator_flag")
