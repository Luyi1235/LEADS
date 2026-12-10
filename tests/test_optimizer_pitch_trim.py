
from scripts.optimize_joint_mission_case import _design_variables


def test_inner_pitch_trim_removes_outer_elevator_design_variable():
    names = [item.name for item in _design_variables("737", pitch_moment_trim=True)]
    assert "elevator_deflection_rad" not in names
    assert "elevator_deflection_rad" in [
        item.name for item in _design_variables("737", pitch_moment_trim=False)
    ]


def test_bwb_inner_pitch_trim_keeps_flap_but_removes_linked_elevon_outer_command():
    names = [item.name for item in _design_variables("bwb", pitch_moment_trim=True)]
    assert "flap_deflection_rad" in names
    assert "aileron_deflection_rad" not in names
    assert "elevator_deflection_rad" not in names
