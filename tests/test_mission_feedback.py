from types import SimpleNamespace

import numpy as np
import pytest

from cross_layout_morphing.mission_feedback import (
    install_sequential_mission_feedback,
    mission_feedback_records,
)


def _segment(tag, initial, lower=-1.0, upper=1.0, final=None, converged=True):
    state = SimpleNamespace(
        unknowns=SimpleNamespace(
            mission={
                "elevator": np.full((3, 1), initial, dtype=float),
                "pitch_angle": np.full((3, 1), initial * 2, dtype=float),
            },
            network={"shaft_speed": np.full((3, 1), initial * 10, dtype=float)},
        ),
        unknowns_lower_bounds=SimpleNamespace(
            mission={
                "elevator": np.full((3, 1), lower, dtype=float),
                "pitch_angle": np.full((3, 1), -10.0, dtype=float),
            },
            network={"shaft_speed": np.full((3, 1), -100.0, dtype=float)},
        ),
        unknowns_upper_bounds=SimpleNamespace(
            mission={
                "elevator": np.full((3, 1), upper, dtype=float),
                "pitch_angle": np.full((3, 1), 10.0, dtype=float),
            },
            network={"shaft_speed": np.full((3, 1), 100.0, dtype=float)},
        ),
        numerics=SimpleNamespace(mission_solver=SimpleNamespace(converged=None)),
        initials=None,
    )
    observed = {}

    def evaluate():
        observed["elevator"] = state.unknowns.mission["elevator"].copy()
        observed["pitch_angle"] = state.unknowns.mission["pitch_angle"].copy()
        observed["shaft_speed"] = state.unknowns.network["shaft_speed"].copy()
        if final is not None:
            state.unknowns.mission["elevator"][:] = final
            state.unknowns.mission["pitch_angle"][:] = final * 2
            state.unknowns.network["shaft_speed"][:] = final * 10
        state.numerics.mission_solver.converged = converged

    return SimpleNamespace(tag=tag, state=state, evaluate=evaluate, observed=observed)


def _mission(*segments):
    def native_converge(mission):
        previous = None
        for segment in mission.segments.values():
            if previous is not None:
                segment.state.initials = previous.state
            segment.evaluate()
            previous = segment

    return SimpleNamespace(
        segments={segment.tag: segment for segment in segments},
        process=SimpleNamespace(converge=native_converge),
    )


def test_feedback_seeds_mission_and_network_unknowns_from_previous_converged_segment():
    climb, cruise, descent = (
        _segment("climb", 0.0, final=0.2),
        _segment("cruise", 0.0, final=0.3),
        _segment("descent", 0.0, final=0.1),
    )
    mission = _mission(climb, cruise, descent)
    history = install_sequential_mission_feedback(mission)
    mission.process.converge(mission)
    assert cruise.observed["elevator"][0, 0] == pytest.approx(0.2)
    assert cruise.observed["shaft_speed"][0, 0] == pytest.approx(2.0)
    assert descent.observed["elevator"][0, 0] == pytest.approx(0.3)
    assert [record.status for record in history] == ["seeded", "seeded"]
    assert len(mission_feedback_records(mission)) == 2


def test_feedback_clips_previous_solution_to_target_segment_bounds():
    climb, cruise = _segment("climb", 0.0, final=0.8), _segment(
        "cruise", 0.0, lower=-0.1, upper=0.3, final=0.0
    )
    mission = _mission(climb, cruise)
    history = install_sequential_mission_feedback(mission)
    mission.process.converge(mission)
    assert cruise.observed["elevator"][0, 0] == pytest.approx(0.3)
    assert "mission.elevator" in history[0].clipped_unknowns


def test_feedback_skips_unconverged_previous_segment_by_default():
    climb = _segment("climb", 0.0, final=0.2, converged=False)
    cruise = _segment("cruise", -0.1, final=0.0)
    mission = _mission(climb, cruise)
    history = install_sequential_mission_feedback(mission)
    mission.process.converge(mission)
    assert cruise.observed["elevator"][0, 0] == pytest.approx(-0.1)
    assert history[0].status == "previous_not_converged"


def test_feedback_relaxation_blends_previous_final_and_target_initial_guess():
    climb = _segment("climb", 0.0, final=0.4)
    cruise = _segment("cruise", -0.2, final=0.0)
    mission = _mission(climb, cruise)
    install_sequential_mission_feedback(mission, relaxation=0.5)
    mission.process.converge(mission)
    assert cruise.observed["elevator"][0, 0] == pytest.approx(0.1)


def test_feedback_can_limit_the_transferred_unknown_keys():
    climb = _segment("climb", 0.0, final=0.4)
    cruise = _segment("cruise", -0.2, final=0.0)
    mission = _mission(climb, cruise)
    install_sequential_mission_feedback(
        mission, unknown_groups=("mission",),
        unknown_keys={"mission": ("elevator",)},
    )
    mission.process.converge(mission)
    assert cruise.observed["elevator"][0, 0] == pytest.approx(0.4)
    assert cruise.observed["pitch_angle"][0, 0] == pytest.approx(-0.4)


def test_feedback_wrapper_restores_segment_evaluate_methods_after_solve():
    climb, cruise = _segment("climb", 0.0, final=0.2), _segment("cruise", 0.0, final=0.3)
    original = cruise.evaluate
    mission = _mission(climb, cruise)
    install_sequential_mission_feedback(mission)
    mission.process.converge(mission)
    assert cruise.evaluate is original


def test_feedback_requires_multiple_segments_and_is_idempotent():
    with pytest.raises(ValueError, match="at least two"):
        install_sequential_mission_feedback(_mission(_segment("only", 0.0, final=0.2)))
    mission = _mission(_segment("climb", 0.0, final=0.2), _segment("cruise", 0.0, final=0.3))
    install_sequential_mission_feedback(mission)
    with pytest.raises(ValueError, match="already installed"):
        install_sequential_mission_feedback(mission)
