import pytest

from cross_layout_morphing.optimization import (
    VLMFlightCondition,
    maximize_morph_lift_to_induced_drag,
)


def test_vlm_flight_condition_accepts_valid_subsonic_case():
    condition = VLMFlightCondition(
        angle_of_attack_deg=3.0,
        mach=0.3,
        speed_of_sound_m_s=340.0,
    )
    assert condition.angle_of_attack_deg == 3.0
    assert condition.mach == 0.3


@pytest.mark.parametrize("mach", [0.0, 1.0, -0.1, float("nan")])
def test_vlm_flight_condition_rejects_invalid_mach(mach):
    with pytest.raises(ValueError, match="mach"):
        VLMFlightCondition(mach=mach)


def test_vlm_flight_condition_rejects_invalid_speed_of_sound():
    with pytest.raises(ValueError, match="speed_of_sound"):
        VLMFlightCondition(speed_of_sound_m_s=0.0)


def test_optimizer_rejects_initial_morph_fraction_outside_bounds():
    with pytest.raises(ValueError, match="initial_alpha"):
        maximize_morph_lift_to_induced_drag(
            None,
            None,
            cg_a=[0.0, 0.0, 0.0],
            cg_b=[0.0, 0.0, 0.0],
            variant="linear",
            initial_alpha=1.1,
        )


def test_optimizer_rejects_nonpositive_iteration_limit():
    with pytest.raises(ValueError, match="max_iterations"):
        maximize_morph_lift_to_induced_drag(
            None,
            None,
            cg_a=[0.0, 0.0, 0.0],
            cg_b=[0.0, 0.0, 0.0],
            variant="linear",
            max_iterations=0,
        )
