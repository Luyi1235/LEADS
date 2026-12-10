from types import SimpleNamespace

import numpy as np
import pytest

from cross_layout_morphing.trim_diagnostics import diagnose_mission_trim


def _segment(
    tag="climb",
    *,
    solver=True,
    force_x=(1.0e-7, 2.0e-7, 3.0e-7),
    force_z=(2.0e-7, 1.0e-7, 2.0e-7),
    moment_y=(1.0e-7, 1.0e-7, 2.0e-7),
    elevator=(-0.1, 0.0, 0.1),
    bounds=(-0.2, 0.2),
    moment_active=True,
):
    n = len(force_x)
    return SimpleNamespace(
        tag=tag,
        flight_dynamics=SimpleNamespace(
            force_x=True,
            force_z=True,
            moment_y=moment_active,
        ),
        state=SimpleNamespace(
            numerics=SimpleNamespace(
                number_of_control_points=n,
                mission_solver=SimpleNamespace(converged=solver),
                network_solver=SimpleNamespace(converged=None),
            ),
            residuals=SimpleNamespace(
                mission=SimpleNamespace(
                    force_x=np.asarray(force_x, dtype=float).reshape(-1, 1),
                    force_z=np.asarray(force_z, dtype=float).reshape(-1, 1),
                    **(
                        {"moment_y": np.asarray(moment_y, dtype=float).reshape(-1, 1)}
                        if moment_y is not None
                        else {}
                    ),
                )
            ),
            unknowns=SimpleNamespace(
                mission={"elevator": np.asarray(elevator, dtype=float).reshape(-1, 1)}
            ),
            unknowns_lower_bounds=SimpleNamespace(
                mission={"elevator": np.full((n, 1), bounds[0], dtype=float)}
            ),
            unknowns_upper_bounds=SimpleNamespace(
                mission={"elevator": np.full((n, 1), bounds[1], dtype=float)}
            ),
        ),
    )


def test_reports_nodewise_force_moment_and_control_diagnostics():
    mission = SimpleNamespace(segments={"climb": _segment()})
    report = diagnose_mission_trim(
        mission,
        residual_tolerances={"force_x": 1.0e-5, "force_z": 1.0e-5, "moment_y": 1.0e-5},
        control_names=("elevator",),
    )
    assert report.passed
    assert report.segments[0].control_point_count == 3
    assert report.segments[0].residual_max_abs["force_x"] == pytest.approx(3.0e-7)
    assert report.segments[0].residual_max_abs["moment_y"] == pytest.approx(2.0e-7)
    assert report.segments[0].control_min["elevator"] == pytest.approx(-0.1)
    assert report.segments[0].control_max["elevator"] == pytest.approx(0.1)


def test_one_bad_control_point_fails_even_when_mean_residual_is_small():
    segment = _segment(moment_y=(0.0, 0.0, 2.0e-3))
    report = diagnose_mission_trim(
        SimpleNamespace(segments={"climb": segment}),
        residual_tolerances={"force_x": 1.0e-5, "force_z": 1.0e-5, "moment_y": 1.0e-5},
    )
    assert not report.passed
    assert any("moment_y residual max" in issue for issue in report.segments[0].issues)


def test_solver_failure_is_not_hidden_by_small_residuals():
    report = diagnose_mission_trim(
        SimpleNamespace(segments={"climb": _segment(solver=False)}),
        residual_tolerances={"force_x": 1.0e-5, "force_z": 1.0e-5},
    )
    assert not report.passed
    assert "mission solver did not report convergence" in report.segments[0].issues


def test_exact_actuator_bound_is_reported_as_saturation_not_violation():
    report = diagnose_mission_trim(
        SimpleNamespace(
            segments={"climb": _segment(elevator=(-0.2, 0.0, 0.2))}
        ),
        residual_tolerances={"force_x": 1.0e-5, "force_z": 1.0e-5},
        control_names=("elevator",),
    )
    segment = report.segments[0]
    assert report.passed
    assert segment.control_bound_hits["elevator"] == 2
    assert segment.control_bound_violations["elevator"] == 0


def test_control_unknown_outside_declared_bounds_fails():
    report = diagnose_mission_trim(
        SimpleNamespace(segments={"climb": _segment(elevator=(-0.1, 0.0, 0.21))}),
        residual_tolerances={"force_x": 1.0e-5, "force_z": 1.0e-5},
        control_names=("elevator",),
    )
    assert not report.passed
    assert report.segments[0].control_bound_violations["elevator"] == 1


def test_infers_only_active_flight_dynamics_residuals():
    segment = _segment(moment_active=False, moment_y=None)
    report = diagnose_mission_trim(
        SimpleNamespace(segments={"climb": segment}),
        control_names=("elevator",),
    )
    assert report.passed
    assert set(report.segments[0].residual_max_abs) == {"force_x", "force_z"}


def test_requested_segment_must_exist():
    mission = SimpleNamespace(segments={"climb": _segment()})
    with pytest.raises(KeyError, match="missing requested segments"):
        diagnose_mission_trim(mission, segment_tags=("climb", "cruise"))


def test_invalid_residual_tolerance_is_rejected():
    mission = SimpleNamespace(segments={"climb": _segment()})
    with pytest.raises(ValueError, match="finite and positive"):
        diagnose_mission_trim(
            mission, residual_tolerances={"moment_y": 0.0}
        )
