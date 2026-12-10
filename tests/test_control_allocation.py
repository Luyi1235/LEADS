import numpy as np
import pytest

from cross_layout_morphing.control_allocation import allocate_control_authority


def test_allocation_maximizes_independence_from_flight_alpha():
    flight = np.array([0.8, -0.12])
    controls = np.array([
        [0.35, -0.2, 0.1],
        [0.01, 0.08, -0.04],
    ])
    allocation = allocate_control_authority(
        flight,
        controls,
        desired_moment_sign=-1.0,
    )

    np.testing.assert_allclose(np.linalg.norm(allocation.weights), 1.0, atol=1e-12)
    np.testing.assert_allclose(
        np.dot(flight, allocation.combined_effectiveness),
        0.0,
        atol=1e-12,
    )
    assert allocation.combined_effectiveness[1] < 0.0
    assert allocation.authority > 0.0

    # Random unit commands in the same admissible nullspace cannot produce
    # a larger determinant than the leading singular direction.
    rng = np.random.default_rng(7)
    coupling = controls.T @ flight
    for _ in range(100):
        candidate = rng.normal(size=3)
        candidate -= coupling * (
            np.dot(coupling, candidate) / np.dot(coupling, coupling)
        )
        candidate /= np.linalg.norm(candidate)
        determinant = abs(
            np.linalg.det(np.column_stack((flight, controls @ candidate)))
        )
        assert determinant <= abs(allocation.determinant) + 1e-12


def test_allocation_rejects_rank_deficient_control_set():
    flight = np.array([1.0, 0.0])
    controls = np.array([[0.2, -0.1], [0.0, 0.0]])
    with pytest.raises(ValueError, match="independent"):
        allocate_control_authority(flight, controls)


def test_allocation_rejects_invalid_shapes_and_nonfinite_values():
    with pytest.raises(ValueError, match="shape"):
        allocate_control_authority(np.ones(3), np.ones((2, 2)))
    with pytest.raises(ValueError, match="finite"):
        allocate_control_authority(np.array([1.0, np.nan]), np.ones((2, 2)))
    with pytest.raises(ValueError, match="desired_moment_sign"):
        allocate_control_authority(np.ones(2), np.ones((2, 2)), desired_moment_sign=0.0)

    
def test_control_effectiveness_schedule_interpolates_inside_sampled_envelope():
    from cross_layout_morphing.control_allocation import ControlEffectivenessSchedule

    schedule = ControlEffectivenessSchedule(
        state_names=("mach",),
        control_names=("elevator", "flap"),
        sample_states=np.array([[0.5], [0.9]]),
        effectiveness=np.array([
            [[1.0, 0.0], [0.0, 2.0]],
            [[3.0, 0.0], [0.0, 4.0]],
        ]),
        neighbors=2,
    )
    np.testing.assert_allclose(schedule.evaluate({"mach": 0.5}), [[1.0, 0.0], [0.0, 2.0]])
    np.testing.assert_allclose(schedule.evaluate([0.7]), [[2.0, 0.0], [0.0, 3.0]])
    with pytest.raises(ValueError, match="outside the sampled"):
        schedule.evaluate([1.0])
    with pytest.raises(ValueError, match="missing schedule features"):
        schedule.evaluate({"alpha_rad": 0.02})


def test_control_effectiveness_schedule_validates_shapes_and_duplicate_names():
    from cross_layout_morphing.control_allocation import ControlEffectivenessSchedule

    with pytest.raises(ValueError, match="unique"):
        ControlEffectivenessSchedule(
            state_names=("mach", "mach"),
            control_names=("elevator",),
            sample_states=np.zeros((2, 2)),
            effectiveness=np.ones((2, 1, 1)),
        )
    with pytest.raises(ValueError, match="shape"):
        ControlEffectivenessSchedule(
            state_names=("mach",),
            control_names=("elevator",),
            sample_states=np.zeros((2, 1)),
            effectiveness=np.ones((2, 2)),
        )


def test_central_difference_control_effectiveness_matches_analytic_jacobian():
    from cross_layout_morphing.control_allocation import estimate_control_effectiveness

    def residual(commands):
        elevator, flap = commands
        return np.array([elevator**2 + 2.0 * flap, 3.0 * elevator - flap])

    reference = np.array([0.2, -0.1])
    jacobian = estimate_control_effectiveness(residual, reference, step=1.0e-4)
    np.testing.assert_allclose(jacobian, [[0.4, 2.0], [3.0, -1.0]], rtol=1.0e-8, atol=1.0e-9)


def test_bounded_control_allocator_reports_saturation_and_residual():
    from cross_layout_morphing.control_allocation import allocate_control_commands

    result = allocate_control_commands(
        np.eye(2),
        np.array([0.8, -0.6]),
        control_names=("elevator", "flap"),
        lower_bounds=np.array([-0.5, -0.5]),
        upper_bounds=np.array([0.5, 0.5]),
        regularization=0.0,
    )
    assert result.success
    np.testing.assert_allclose(result.commands, [0.5, -0.5], atol=1.0e-8)
    np.testing.assert_allclose(result.achieved_residual, [0.5, -0.5], atol=1.0e-8)
    assert result.saturated_controls == ("elevator", "flap")
    assert result.weighted_residual_norm == pytest.approx(np.sqrt(0.1))


def test_scheduled_control_allocation_uses_state_specific_matrix():
    from cross_layout_morphing.control_allocation import (
        ControlEffectivenessSchedule,
        allocate_scheduled_controls,
    )

    schedule = ControlEffectivenessSchedule(
        state_names=("layout_fraction", "mach"),
        control_names=("elevator", "flap"),
        sample_states=np.array([[0.0, 0.5], [1.0, 0.9]]),
        effectiveness=np.array([
            [[1.0, 0.0], [0.0, 1.0]],
            [[2.0, 0.0], [0.0, 2.0]],
        ]),
        state_scales=np.array([1.0, 0.4]),
        neighbors=2,
    )
    result = allocate_scheduled_controls(
        schedule,
        {"layout_fraction": 0.5, "mach": 0.7},
        [0.2, -0.1],
        lower_bounds=[-0.3, -0.3],
        upper_bounds=[0.3, 0.3],
        regularization=0.0,
    )
    np.testing.assert_allclose(result.effectiveness, [[1.5, 0.0], [0.0, 1.5]])
    np.testing.assert_allclose(result.allocation.commands, [0.2 / 1.5, -0.1 / 1.5])

    
def test_native_vlm_derivatives_are_extracted_by_physical_control_channel():
    from types import SimpleNamespace

    from cross_layout_morphing.control_allocation import (
        extract_native_vlm_trim_effectiveness,
    )

    derivatives = SimpleNamespace(
        Clift_alpha=np.array([[5.0], [7.0]]),
        CM_alpha=np.array([[-0.4], [-0.6]]),
        Clift_delta_e=np.array([[1.0], [1.4]]),
        CM_delta_e=np.array([[0.1], [0.3]]),
        Clift_delta_f=np.array([[0.5], [0.7]]),
        CM_delta_f=np.array([[-0.05], [-0.07]]),
        Clift_delta_pe=np.array([[0.8], [1.0]]),
        CM_delta_pe=np.array([[0.2], [0.4]]),
    )
    conditions = SimpleNamespace(
        static_stability=SimpleNamespace(derivatives=derivatives)
    )
    flight, controls = extract_native_vlm_trim_effectiveness(
        conditions,
        {"elevator": "e", "flap": "f", "outboard_elevon": "pe"},
    )
    np.testing.assert_allclose(flight, [6.0, -0.5])
    np.testing.assert_allclose(
        controls,
        [[1.2, 0.6, 0.9], [0.2, -0.06, 0.3]],
    )
    flight_at_node, controls_at_node = extract_native_vlm_trim_effectiveness(
        conditions,
        {"elevator": "e", "outboard_elevon": "pe"},
        point_index=0,
    )
    np.testing.assert_allclose(flight_at_node, [5.0, -0.4])
    np.testing.assert_allclose(controls_at_node, [[1.0, 0.8], [0.1, 0.2]])


def test_native_vlm_schedule_builder_uses_all_sample_conditions():
    from types import SimpleNamespace

    from cross_layout_morphing.control_allocation import (
        build_native_vlm_control_effectiveness_schedule,
    )

    conditions = []
    for scale in (1.0, 2.0):
        conditions.append(SimpleNamespace(
            static_stability=SimpleNamespace(derivatives=SimpleNamespace(
                Clift_alpha=np.array([[5.0]]),
                CM_alpha=np.array([[-0.5]]),
                Clift_delta_e=np.array([[scale]]),
                CM_delta_e=np.array([[0.1 * scale]]),
            ))
        ))
    schedule = build_native_vlm_control_effectiveness_schedule(
        state_names=("mach",),
        control_channels={"elevator": "e"},
        sample_states=np.array([[0.5], [0.9]]),
        native_conditions=conditions,
        neighbors=2,
    )
    np.testing.assert_allclose(schedule.evaluate([0.5]), [[1.0], [0.1]])
    np.testing.assert_allclose(schedule.evaluate([0.9]), [[2.0], [0.2]])

    
def test_native_vlm_schedule_can_be_built_from_mission_state_histories():
    from types import SimpleNamespace

    from cross_layout_morphing.control_allocation import (
        build_native_vlm_schedule_from_mission,
    )

    def make_segment(mach, alpha, cg_x, derivative):
        n = len(mach)
        derivatives = SimpleNamespace(
            Clift_alpha=np.full((n, 1), 5.0),
            CM_alpha=np.full((n, 1), -0.5),
            Clift_delta_e=np.asarray(derivative, dtype=float).reshape(n, 1),
            CM_delta_e=0.1 * np.asarray(derivative, dtype=float).reshape(n, 1),
        )
        conditions = SimpleNamespace(
            freestream=SimpleNamespace(mach_number=np.asarray(mach).reshape(n, 1)),
            aerodynamics=SimpleNamespace(
                angles=SimpleNamespace(alpha=np.asarray(alpha).reshape(n, 1))
            ),
            weights=SimpleNamespace(
                vehicle=SimpleNamespace(
                    global_center_of_gravity=np.column_stack((
                        cg_x, np.zeros(n), np.zeros(n)
                    ))
                )
            ),
            static_stability=SimpleNamespace(derivatives=derivatives),
        )
        return SimpleNamespace(conditions=conditions)

    mission = SimpleNamespace(segments={
        "climb": make_segment([0.3, 0.4], [0.02, 0.03], [18.0, 18.1], [1.0, 1.2]),
        "cruise": make_segment([0.7, 0.78], [0.04, 0.05], [18.2, 18.3], [1.4, 1.6]),
    })
    schedule = build_native_vlm_schedule_from_mission(
        mission,
        {"elevator": "e"},
        layout_fraction=0.0,
        segment_tags=("climb", "cruise"),
        state_names=("layout_fraction", "mach", "alpha_rad", "cg_x_m"),
        neighbors=4,
    )
    assert schedule.sample_states.shape == (4, 4)
    np.testing.assert_allclose(schedule.effectiveness[:, 0, 0], [1.0, 1.2, 1.4, 1.6])
    np.testing.assert_allclose(schedule.effectiveness[:, 1, 0], [0.1, 0.12, 0.14, 0.16])

    
def test_native_vlm_schedule_combines_737_and_bwb_layout_samples():
    from types import SimpleNamespace

    from cross_layout_morphing.control_allocation import (
        build_native_vlm_schedule_from_missions,
    )

    def mission(derivative):
        conditions = SimpleNamespace(
            freestream=SimpleNamespace(mach_number=np.array([[0.7]])),
            aerodynamics=SimpleNamespace(angles=SimpleNamespace(alpha=np.array([[0.04]]))),
            weights=SimpleNamespace(
                vehicle=SimpleNamespace(global_center_of_gravity=np.array([[18.0, 0.0, 0.0]]))
            ),
            static_stability=SimpleNamespace(derivatives=SimpleNamespace(
                Clift_alpha=np.array([[5.0]]),
                CM_alpha=np.array([[-0.5]]),
                Clift_delta_e=np.array([[derivative]]),
                CM_delta_e=np.array([[0.1 * derivative]]),
            )),
        )
        return SimpleNamespace(segments={
            "cruise": SimpleNamespace(conditions=conditions)
        })

    schedule = build_native_vlm_schedule_from_missions(
        {0.0: mission(1.0), 1.0: mission(2.0)},
        {"elevator": "e"},
        segment_tags=("cruise",),
        neighbors=2,
    )
    np.testing.assert_allclose(schedule.sample_states[:, 0], [0.0, 1.0])
    np.testing.assert_allclose(schedule.evaluate([0.5, 0.7, 0.04, 18.0]), [[1.5], [0.15]])

    
def test_allocate_mission_segment_commands_uses_state_specific_effectiveness():
    from cross_layout_morphing.control_allocation import (
        ControlEffectivenessSchedule,
        allocate_mission_segment_commands,
    )

    schedule = ControlEffectivenessSchedule(
        state_names=("mach",),
        control_names=("elevator", "flap"),
        sample_states=np.array([[0.5], [0.9]]),
        effectiveness=np.array([
            [[1.0, 0.0], [0.0, 1.0]],
            [[2.0, 0.0], [0.0, 2.0]],
        ]),
        neighbors=2,
    )
    commands = allocate_mission_segment_commands(
        schedule,
        {"climb": {"mach": 0.5}, "cruise": {"mach": 0.9}},
        {"climb": [0.1, 0.2], "cruise": [0.2, 0.4]},
        lower_bounds=[-0.5, -0.5],
        upper_bounds=[0.5, 0.5],
        regularization=0.0,
    )
    np.testing.assert_allclose(list(commands["climb"].values()), [0.1, 0.2])
    np.testing.assert_allclose(list(commands["cruise"].values()), [0.1, 0.2])

    
def test_control_allocator_accepts_one_sided_infinite_actuator_bounds():
    from cross_layout_morphing.control_allocation import allocate_control_commands

    result = allocate_control_commands(
        np.eye(2),
        [0.2, 0.3],
        lower_bounds=[-np.inf, 0.0],
        upper_bounds=[np.inf, np.inf],
        regularization=0.0,
    )
    assert result.success
    np.testing.assert_allclose(result.commands, [0.2, 0.3], atol=1.0e-8)


def test_schedule_interpolation_reports_support_and_jacobian_conditioning():
    from cross_layout_morphing.control_allocation import ControlEffectivenessSchedule

    schedule = ControlEffectivenessSchedule(
        state_names=("mach",),
        control_names=("elevator", "flap"),
        sample_states=np.array([[0.5], [0.9]]),
        effectiveness=np.array([
            [[1.0, 0.0], [0.0, 2.0]],
            [[3.0, 0.0], [0.0, 4.0]],
        ]),
        neighbors=2,
    )
    matrix, report = schedule.evaluate_with_diagnostics({"mach": 0.7})
    np.testing.assert_allclose(matrix, [[2.0, 0.0], [0.0, 3.0]])
    assert report["sample_indices"] == (0, 1)
    np.testing.assert_allclose(report["interpolation_weights"], [0.5, 0.5])
    assert report["nearest_normalized_distance"] == pytest.approx(0.5)
    assert report["effective_sample_size"] == pytest.approx(2.0)
    assert report["rank"] == 2
    assert report["condition_number"] == pytest.approx(1.5)
    assert report["exact_sample_match"] is False

    exact_matrix, exact_report = schedule.evaluate_with_diagnostics([0.5])
    np.testing.assert_allclose(exact_matrix, [[1.0, 0.0], [0.0, 2.0]])
    assert exact_report["exact_sample_match"] is True
    assert exact_report["effective_sample_size"] == pytest.approx(1.0)


def test_schedule_diagnostics_expose_rank_deficient_control_jacobian():
    from cross_layout_morphing.control_allocation import ControlEffectivenessSchedule

    schedule = ControlEffectivenessSchedule(
        state_names=("mach",),
        control_names=("elevator", "flap"),
        sample_states=np.array([[0.5], [0.9]]),
        effectiveness=np.array([
            [[1.0, 2.0], [0.0, 0.0]],
            [[2.0, 4.0], [0.0, 0.0]],
        ]),
        neighbors=2,
    )
    _, report = schedule.evaluate_with_diagnostics([0.7])
    assert report["rank"] == 1
    assert np.isinf(report["condition_number"])
