import types

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from cross_layout_morphing.adapters.rcaide_vlm_objective import (
    make_alpha_conditions_provider,
)
from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch
from cross_layout_morphing.geometry.sections import SectionedSurface
from cross_layout_morphing.optimization import MorphOptimizationProblem
from cross_layout_morphing.trim import (
    NativeVLMTrimProblem,
    TrimmedMorphOptimizationProblem,
)


class FakeData(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        self[name] = value


def make_aircraft(sweep, twist):
    span = np.linspace(0.0, 1.0, 4)
    curve = np.linspace(0.0, 1.0, 5)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")
    points = np.stack((
        curve_mesh + sweep * span_mesh,
        span_mesh,
        twist * span_mesh * curve_mesh,
    ), axis=-1)
    return AircraftGeometry({
        "wing": SurfacePatch(
            "wing", "wing", SectionedSurface(span, curve, points)
        )
    })


def make_morph_problem(*, flight_alpha=False, n_modes=1):
    aircraft_a = make_aircraft(.08, .01)
    aircraft_b = make_aircraft(.24, .08)
    surface = aircraft_a.patches["wing"].surface
    modes = np.zeros((n_modes,) + surface.points.shape)
    modes[0, :, :, 2] = .05 * surface.span_eta[:, None] * surface.curve_eta[None, :]
    if n_modes > 1:
        modes[1, :, :, 0] = (
            .025 * surface.span_eta[:, None] * surface.curve_eta[None, :]
        )
    return MorphOptimizationProblem(
        aircraft_a, aircraft_b,
        aerodynamic_objective=lambda lattice, design: jnp.asarray(0.0),
        shape_modes={"wing": modes},
        coefficient_bounds=(-.12, .12),
        initial_alpha=.4,
        flight_alpha_bounds=(-.1, .2) if flight_alpha else None,
        initial_flight_alpha=.03,
        enforce_c0=False,
    )


class FakeNativeVLM:
    def evaluate(self, distribution, design):
        layout, elevator, flight_alpha = design[:3]
        extra = design[3] if len(design) > 3 else 0.0
        mean_x = jnp.mean(distribution.XC)
        lift = .2 + 1.5 * flight_alpha + .1 * elevator + .02 * layout + .01 * mean_x + .08 * extra
        moment = .02 + .1 * flight_alpha - .4 * elevator - .01 * layout + .002 * mean_x + .04 * extra
        drag = (
            .02 + .003 * layout + .001 * flight_alpha**2 + .002 * elevator**2
            + .03 * (extra - .04) ** 2
        )
        return types.SimpleNamespace(
            CLift=jnp.reshape(lift, (1, 1)),
            CM=jnp.reshape(moment, (1, 1)),
            CDrag_induced=jnp.reshape(drag, (1, 1)),
        )


def test_alpha_conditions_provider_inserts_dynamic_alpha_without_mutating_baseline():
    baseline = FakeData()
    baseline.aerodynamics = FakeData()
    baseline.aerodynamics.angles = FakeData()
    baseline.aerodynamics.angles.beta = np.array([[.02]])
    baseline.freestream = FakeData()
    baseline.freestream.mach_number = np.array([[.3]])
    baseline.freestream.velocity = np.array([[102.]])
    baseline.static_stability = FakeData()
    baseline.static_stability.pitch_rate = np.zeros((1, 1))
    baseline.static_stability.roll_rate = np.zeros((1, 1))
    baseline.static_stability.yaw_rate = np.zeros((1, 1))

    provider = make_alpha_conditions_provider(FakeData, baseline)
    conditions = provider(jnp.asarray([.4, .1, .07]), jnp, baseline)
    np.testing.assert_allclose(np.asarray(conditions.aerodynamics.angles.alpha), [[.07]])
    np.testing.assert_array_equal(conditions.aerodynamics.angles.beta, [[.02]])
    np.testing.assert_array_equal(baseline.aerodynamics.angles.beta, [[.02]])
    assert conditions is not baseline

    # The optimizer's explicit layout/flight/control ordering is
    # [layout_fraction, flight_alpha, control_mode].
    explicit_provider = make_alpha_conditions_provider(
        FakeData, baseline, design_index=1
    )
    explicit = explicit_provider(jnp.asarray([.4, .07, -.1]), jnp, baseline)
    np.testing.assert_allclose(
        np.asarray(explicit.aerodynamics.angles.alpha), [[.07]]
    )




def test_native_trim_shares_flight_alpha_slot_with_morph_geometry_design():
    morph = make_morph_problem(flight_alpha=True)
    assert morph.has_flight_alpha
    problem = NativeVLMTrimProblem(
        morph,
        FakeNativeVLM(),
        target_lift_coefficient=.35,
    )
    evaluation = problem.evaluate(
        jnp.asarray([.07, .04]),
        jnp.asarray(.4),
        xp=jnp,
    )
    assert np.isfinite(float(evaluation.lift_coefficient))
    assert np.isfinite(float(evaluation.pitching_moment_coefficient))


def test_native_vlm_trim_solves_lift_and_pitch_moment_and_implicit_drag_gradient():
    problem = NativeVLMTrimProblem(
        make_morph_problem(),
        FakeNativeVLM(),
        target_lift_coefficient=.35,
    )
    initial = jnp.asarray([.08, .06])

    def trimmed_drag(fraction):
        return problem.trimmed_induced_drag(
            fraction,
            initial,
            tolerance=1.e-11,
            damping=1.e-10,
            maximum_step_norm=.25,
        )

    fraction = jnp.asarray(.43)
    solution = problem.evaluate_trimmed(
        fraction,
        initial,
        tolerance=1.e-11,
        damping=1.e-10,
        maximum_step_norm=.25,
    )
    assert bool(solution.trim.converged)
    assert float(solution.trim.residual_norm) < 1.e-10
    assert abs(float(solution.evaluation.lift_coefficient - .35)) < 1.e-10
    assert abs(float(solution.evaluation.pitching_moment_coefficient)) < 1.e-10

    automatic = jax.jit(jax.grad(trimmed_drag))(fraction)
    step = 1.e-4
    finite = (trimmed_drag(fraction + step) - trimmed_drag(fraction - step)) / (2 * step)
    np.testing.assert_allclose(
        np.asarray(automatic), np.asarray(finite), rtol=2.e-5, atol=2.e-7
    )


def test_weight_based_native_trim_uses_layout_dependent_reference_area():
    morph = make_morph_problem()

    class WeightAwareNative(FakeNativeVLM):
        def _reference_geometry(self, distribution, design, xp):
            area = 10.0 + 2.0 * design[0]
            return area, 5.0, area / 5.0

    problem = NativeVLMTrimProblem(
        morph,
        WeightAwareNative(),
        weight_provider=lambda fraction, xp: 1000.0 + 100.0 * fraction,
        dynamic_pressure=100.0,
    )
    result = problem.evaluate(jnp.asarray([.08, .06]), jnp.asarray(.4), xp=jnp)
    expected = (1000.0 + 100.0 * .4) / (100.0 * (10.0 + 2.0 * .4))
    np.testing.assert_allclose(float(result.target_lift_coefficient), expected)


def test_native_trim_rejects_missing_control_mode_and_invalid_target_configuration():
    morph = make_morph_problem()
    with pytest.raises(ValueError, match="at least one shape mode"):
        NativeVLMTrimProblem(
            MorphOptimizationProblem(
                morph.aircraft_a, morph.aircraft_b,
                lambda lattice, design: jnp.asarray(0.0),
                enforce_c0=False,
            ),
            FakeNativeVLM(),
            target_lift_coefficient=.3,
        )
    with pytest.raises(ValueError, match="exactly one"):
        NativeVLMTrimProblem(
            morph, FakeNativeVLM(),
            target_lift_coefficient=.3,
            weight_provider=lambda fraction, xp: 1000.0,
            dynamic_pressure=100.0,
        )


def test_native_vlm_objective_supports_differentiable_center_of_gravity_provider():
    from cross_layout_morphing.adapters.rcaide_vlm_objective import (
        NativeRCAIDEVLMObjective,
    )
    from cross_layout_morphing.adapters.sectioned_vlm import VLMDistribution

    def fake_solver(conditions, settings, geometry, VD=None):
        cg_x = geometry.mass_properties.center_of_gravity[0, 0]
        return types.SimpleNamespace(CM=jnp.reshape(cg_x, (1, 1)))

    objective = NativeRCAIDEVLMObjective(
        Data=FakeData,
        vlm_solver=fake_solver,
        array_namespace=lambda *values: jnp,
        patch_ids=("wing",),
        center_of_gravity_a=np.asarray([0.0, 0.0, 0.0]),
        center_of_gravity_b=np.asarray([1.0, 0.0, 0.0]),
        conditions=FakeData(),
        settings=FakeData(),
        scalarizer=lambda result, design: result.CM[0, 0],
        reference_geometry_provider=lambda design, xp, distribution: (
            xp.asarray(1.0), xp.asarray(1.0), xp.asarray(1.0)
        ),
        center_of_gravity_provider=lambda design, xp: xp.asarray(
            [design[0] ** 2, 0.0, 0.0]
        ),
    )
    distribution = VLMDistribution(
        n_w=1,
        n_cp=2,
        n_sw=np.asarray([[1]]),
        n_cw=np.asarray([[2]]),
        XC=jnp.zeros((1, 2)),
        wing_areas=jnp.asarray([[1.0]]),
    )

    def moment_at_layout(fraction):
        result = objective.evaluate(
            distribution, jnp.asarray([fraction])
        )
        return result.CM[0, 0]

    value = jnp.asarray(0.4)
    np.testing.assert_allclose(float(moment_at_layout(value)), 0.16)
    np.testing.assert_allclose(float(jax.grad(moment_at_layout)(value)), 0.8)


def test_native_trim_accepts_outer_shape_parameters_and_enforces_control_bounds():
    morph = make_morph_problem(n_modes=2)
    problem = NativeVLMTrimProblem(
        morph,
        FakeNativeVLM(),
        target_lift_coefficient=.35,
        flight_alpha_bounds=(-.1, .2),
    )
    initial = jnp.asarray([.08, .06])
    parameters = jnp.asarray([.025])

    solution = problem.evaluate_trimmed(
        jnp.asarray(.43),
        initial,
        design_parameters=parameters,
        tolerance=1.e-11,
        damping=1.e-10,
    )
    assert bool(solution.trim.converged)
    assert float(solution.trim.residual_norm) < 1.e-10
    assert -.1 < float(solution.trim.controls[0]) < .2
    assert -.12 < float(solution.trim.controls[1]) < .12

    objective = lambda value: problem.trimmed_induced_drag(
        jnp.asarray(.43),
        initial,
        design_parameters=value,
        tolerance=1.e-11,
        damping=1.e-10,
    )
    automatic = jax.grad(objective)(parameters)
    step = 1.e-4
    direction = jnp.asarray([step])
    finite = (objective(parameters + direction) - objective(parameters - direction)) / (2 * step)
    np.testing.assert_allclose(
        np.asarray(automatic), np.asarray([finite]), rtol=3.e-4, atol=2.e-6
    )


def test_native_trim_rejects_initial_controls_outside_declared_bounds():
    problem = NativeVLMTrimProblem(
        make_morph_problem(),
        FakeNativeVLM(),
        target_lift_coefficient=.35,
        flight_alpha_bounds=(-.1, .2),
    )
    with pytest.raises(ValueError, match="outside its declared trim bounds"):
        problem.solve(jnp.asarray(.4), np.asarray([.25, 0.0]))


def test_trimmed_morph_optimizer_differentiates_and_reduces_trimmed_drag():
    morph = make_morph_problem(n_modes=2)
    trim_problem = NativeVLMTrimProblem(
        morph,
        FakeNativeVLM(),
        target_lift_coefficient=.35,
        flight_alpha_bounds=(-.1, .2),
    )
    optimizer = TrimmedMorphOptimizationProblem(
        trim_problem,
        initial_controls=np.asarray([.08, .06]),
        layout_bounds=(0.0, 1.0),
        initial_layout_fraction=.4,
        design_parameter_bounds=(np.asarray([-.1]), np.asarray([.1])),
        initial_design_parameters=np.asarray([0.0]),
        control_effort_weight=.01,
        design_regularization_weight=.002,
        solver_options={"tolerance": 1.e-10, "damping": 1.e-10},
    )
    design = jnp.asarray([.43, .02])
    objective = lambda value: optimizer.objective(value, xp=jnp)
    automatic = jax.jit(jax.grad(objective))(design)
    step = 1.e-4
    finite = []
    for index in range(2):
        direction = jnp.zeros((2,)).at[index].set(step)
        finite.append(
            float((objective(design + direction) - objective(design - direction)) / (2 * step))
        )
    np.testing.assert_allclose(
        np.asarray(automatic), np.asarray(finite), rtol=5.e-4, atol=3.e-6
    )

    initial_objective = float(objective(optimizer.initial_design))
    result = optimizer.minimize(
        max_iterations=60,
        learning_rate=.01,
        gradient_tolerance=1.e-5,
        jit=False,
    )
    assert result.trim_converged
    assert result.objective < initial_objective
    assert 0.0 <= result.design[0] <= 1.0
    assert -.1 <= result.design[1] <= .1
    assert np.all(np.isfinite(result.trim_controls))
