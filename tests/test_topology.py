import numpy as np
import pytest

from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch
from cross_layout_morphing.geometry.sections import SectionedSurface
from cross_layout_morphing.geometry.topology import (
    PatchLifecycle,
    TopologyTransition,
    assert_topology_transition_compatible,
    patch_activation_weights,
    topology_aware_morph_aircraft_points,
)


def make_surface(offset=0.0):
    eta = np.linspace(0.0, 1.0, 4)
    span, curve = np.meshgrid(eta, eta, indexing="ij")
    points = np.stack(
        (
            span + offset,
            curve - 0.25 * span + offset,
            0.1 * np.sin(np.pi * curve) + offset,
        ),
        axis=-1,
    )
    return SectionedSurface(eta, eta, points)


def make_aircraft(offset=0.0):
    root = make_surface(offset)
    return AircraftGeometry(
        {
            "fuselage": SurfacePatch("fuselage", "body", root),
            "horizontal_tail": SurfacePatch(
                "horizontal_tail", "horizontal_tail", make_surface(offset + 1.0),
                parent_id="fuselage",
            ),
            "vertical_tail_left": SurfacePatch(
                "vertical_tail_left", "vertical_tail", make_surface(offset + 2.0),
                parent_id="fuselage", side="negative",
            ),
            "vertical_tail_right": SurfacePatch(
                "vertical_tail_right", "vertical_tail", make_surface(offset + 3.0),
                parent_id="fuselage", side="positive",
            ),
        },
        name="topology-test-aircraft",
    )


def make_transition():
    return TopologyTransition(
        {
            "fuselage": PatchLifecycle("fuselage"),
            "horizontal_tail": PatchLifecycle(
                "horizontal_tail",
                source_weight=1.0,
                target_weight=0.0,
                fade_start=0.75,
                fade_end=1.0,
            ),
            "vertical_tail_left": PatchLifecycle(
                "vertical_tail_left",
                source_weight=0.5,
                target_weight=1.0,
            ),
            "vertical_tail_right": PatchLifecycle(
                "vertical_tail_right",
                source_weight=0.5,
                target_weight=1.0,
            ),
        },
        name="conventional-to-bwb",
    )


def test_patch_lifecycle_smoothstep_endpoints_and_midpoint():
    lifecycle = PatchLifecycle(
        "new_tail",
        source_weight=0.0,
        target_weight=1.0,
        fade_start=0.2,
        fade_end=0.8,
    )
    assert lifecycle.weight(0.0) == pytest.approx(0.0)
    assert lifecycle.weight(0.2) == pytest.approx(0.0)
    assert lifecycle.weight(0.5) == pytest.approx(0.5)
    assert lifecycle.weight(0.8) == pytest.approx(1.0)
    assert lifecycle.weight(1.0) == pytest.approx(1.0)


def test_patch_lifecycle_linear_profile():
    lifecycle = PatchLifecycle(
        "tail",
        source_weight=1.0,
        target_weight=0.0,
        easing="linear",
    )
    assert lifecycle.weight(0.25) == pytest.approx(0.75)
    assert lifecycle.weight(0.75) == pytest.approx(0.25)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"patch_id": ""},
        {"patch_id": " tail"},
        {"patch_id": "tail", "source_weight": -0.1},
        {"patch_id": "tail", "target_weight": 1.1},
        {"patch_id": "tail", "fade_start": 0.8, "fade_end": 0.2},
        {"patch_id": "tail", "fade_start": 0.5, "fade_end": 0.5},
        {"patch_id": "tail", "easing": "cosine"},
    ],
)
def test_patch_lifecycle_rejects_invalid_configuration(kwargs):
    with pytest.raises((TypeError, ValueError)):
        PatchLifecycle(**kwargs)


def test_topology_transition_is_sorted_and_immutable():
    transition = make_transition()
    assert transition.patch_ids == (
        "fuselage",
        "horizontal_tail",
        "vertical_tail_left",
        "vertical_tail_right",
    )
    with pytest.raises(TypeError):
        transition.lifecycles["new"] = PatchLifecycle("new")


def test_transition_requires_exact_patch_inventory():
    aircraft_a = make_aircraft()
    aircraft_b = make_aircraft(0.2)
    full_transition = make_transition()
    incomplete = TopologyTransition(
        {
            patch_id: full_transition.lifecycles[patch_id]
            for patch_id in aircraft_a.patch_ids[:-1]
        }
    )
    with pytest.raises(ValueError, match="exactly one lifecycle"):
        assert_topology_transition_compatible(aircraft_a, aircraft_b, incomplete)


def test_topology_aware_morph_returns_points_and_component_weights():
    aircraft_a = make_aircraft()
    aircraft_b = make_aircraft(0.2)
    transition = make_transition()

    start = topology_aware_morph_aircraft_points(
        aircraft_a, aircraft_b, 0.0, transition
    )
    middle = topology_aware_morph_aircraft_points(
        aircraft_a, aircraft_b, 0.5, transition
    )
    end = topology_aware_morph_aircraft_points(
        aircraft_a, aircraft_b, 1.0, transition
    )

    assert tuple(start.points) == aircraft_a.patch_ids
    np.testing.assert_allclose(
        start.points["fuselage"], aircraft_a.patches["fuselage"].surface.points
    )
    np.testing.assert_allclose(
        end.points["fuselage"], aircraft_b.patches["fuselage"].surface.points
    )
    assert start.activation_weights["horizontal_tail"] == pytest.approx(1.0)
    assert middle.activation_weights["horizontal_tail"] == pytest.approx(1.0)
    assert end.activation_weights["horizontal_tail"] == pytest.approx(0.0)
    assert start.activation_weights["vertical_tail_left"] == pytest.approx(0.5)
    assert end.activation_weights["vertical_tail_left"] == pytest.approx(1.0)


def test_activation_weights_are_bounded_and_monotonic_for_birth_and_death():
    transition = make_transition()
    samples = np.linspace(0.0, 1.0, 31)
    weights = [patch_activation_weights(transition, alpha) for alpha in samples]

    new_tail = np.asarray([item["vertical_tail_left"] for item in weights])
    disappearing_tail = np.asarray([item["horizontal_tail"] for item in weights])
    assert np.all((new_tail >= 0.0) & (new_tail <= 1.0))
    assert np.all(np.diff(new_tail) >= -1.0e-14)
    assert np.all(np.diff(disappearing_tail) <= 1.0e-14)


def test_topology_activation_and_geometry_are_jax_differentiable():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    aircraft_a = make_aircraft()
    aircraft_b = make_aircraft(0.2)
    transition = make_transition()

    def objective(alpha):
        state = topology_aware_morph_aircraft_points(
            aircraft_a, aircraft_b, alpha, transition, xp=jnp
        )
        geometry_term = sum(
            jnp.sum(points * points) for points in state.points.values()
        )
        activation_term = sum(state.activation_weights.values())
        return geometry_term + activation_term

    gradient = jax.jit(jax.grad(objective))(0.4)
    assert np.isfinite(np.asarray(gradient))


def test_smoothstep_activation_has_zero_endpoint_derivatives():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    lifecycle = PatchLifecycle(
        "appearing",
        source_weight=0.0,
        target_weight=1.0,
        fade_start=0.0,
        fade_end=1.0,
    )
    derivative = jax.jit(
        jax.grad(lambda alpha: lifecycle.weight(alpha, xp=jnp))
    )
    assert float(derivative(0.0)) == pytest.approx(0.0, abs=1.0e-7)
    assert float(derivative(1.0)) == pytest.approx(0.0, abs=1.0e-7)
