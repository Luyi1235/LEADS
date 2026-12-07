import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from cross_layout_morphing.adapters.sectioned_vlm import (
    sectioned_aircraft_to_vlm_distribution,
)
from cross_layout_morphing.geometry.aircraft import (
    AircraftGeometry,
    SurfacePatch,
    morph_aircraft_points,
)
from cross_layout_morphing.geometry.sections import SectionedSurface
from cross_layout_morphing.optimization import MorphOptimizationProblem


def make_aircraft(sweep, twist):
    span = np.linspace(0.0, 1.0, 5)
    curve = np.linspace(0.0, 1.0, 6)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")
    points = np.stack(
        (
            curve_mesh + sweep * span_mesh,
            span_mesh,
            twist * span_mesh * curve_mesh,
        ),
        axis=-1,
    )
    return AircraftGeometry({
        "wing": SurfacePatch(
            "wing", "wing", SectionedSurface(span, curve, points)
        )
    })


def lattice_at(aircraft_a, aircraft_b, alpha, *, xp):
    points = morph_aircraft_points(
        aircraft_a, aircraft_b, alpha, xp=xp
    )
    return sectioned_aircraft_to_vlm_distribution(
        aircraft_a, points, xp=xp
    )


def test_morph_optimization_objective_gradient_matches_finite_difference():
    aircraft_a = make_aircraft(0.08, 0.01)
    aircraft_b = make_aircraft(0.24, 0.08)
    target_lattice = lattice_at(
        aircraft_a, aircraft_b, 0.63, xp=jnp
    )
    target_x = float(np.asarray(jnp.mean(target_lattice.XC)))
    target_z = float(np.asarray(jnp.mean(target_lattice.ZC)))

    def aerodynamic_objective(lattice, design):
        del design
        return (
            (jnp.mean(lattice.XC) - target_x) ** 2
            + 0.4 * (jnp.mean(lattice.ZC) - target_z) ** 2
        )

    problem = MorphOptimizationProblem(
        aircraft_a,
        aircraft_b,
        aerodynamic_objective,
        enforce_c0=False,
    )

    def objective(design):
        return problem.objective(design, xp=jnp)

    design = jnp.asarray([0.37])
    automatic = jax.jit(jax.grad(objective))(design)
    step = 1.0e-3
    direction = jnp.asarray([step])
    finite_difference = (
        objective(design + direction) - objective(design - direction)
    ) / (2.0 * step)
    np.testing.assert_allclose(
        np.asarray(automatic[0]),
        np.asarray(finite_difference),
        rtol=3.0e-3,
        atol=3.0e-5,
    )


def test_shape_modes_are_differentiable_and_regularized():
    aircraft_a = make_aircraft(0.08, 0.01)
    aircraft_b = make_aircraft(0.24, 0.08)
    surface = aircraft_a.patches["wing"].surface
    span_mesh, curve_mesh = np.meshgrid(
        surface.span_eta, surface.curve_eta, indexing="ij"
    )
    mode = np.zeros((1,) + surface.points.shape)
    mode[0, :, :, 2] = 0.08 * span_mesh * curve_mesh

    def aerodynamic_objective(lattice, design):
        return (
            (jnp.mean(lattice.XC) - 0.4) ** 2
            + (jnp.mean(lattice.ZC) - 0.025 - 0.01 * design[1]) ** 2
        )

    problem = MorphOptimizationProblem(
        aircraft_a,
        aircraft_b,
        aerodynamic_objective,
        shape_modes={"wing": mode},
        coefficient_bounds=(-0.5, 0.5),
        shape_regularization_weight=0.02,
        enforce_c0=False,
    )
    design = jnp.asarray([0.4, 0.1])
    components = problem.objective_components(design, xp=jnp)
    gradient = jax.jit(jax.grad(
        lambda value: problem.objective(value, xp=jnp)
    ))(design)
    assert components["shape_regularization"] > 0.0
    assert np.all(np.isfinite(np.asarray(gradient)))
    assert gradient.shape == (2,)


def test_bounded_adam_finds_target_morph_fraction():
    aircraft_a = make_aircraft(0.08, 0.01)
    aircraft_b = make_aircraft(0.24, 0.08)
    target_lattice = lattice_at(
        aircraft_a, aircraft_b, 0.72, xp=jnp
    )
    target_x = float(np.asarray(jnp.mean(target_lattice.XC)))

    def aerodynamic_objective(lattice, design):
        del design
        return (jnp.mean(lattice.XC) - target_x) ** 2

    problem = MorphOptimizationProblem(
        aircraft_a,
        aircraft_b,
        aerodynamic_objective,
        initial_alpha=0.15,
        alpha_bounds=(0.0, 1.0),
        enforce_c0=False,
    )
    result = problem.minimize(
        max_iterations=400,
        learning_rate=0.025,
        gradient_tolerance=1.0e-7,
    )
    assert result.design[0] == pytest.approx(0.72, abs=2.0e-4)
    assert result.objective < 1.0e-10
    assert result.iterations > 1
    assert result.components["aerodynamic"] == pytest.approx(result.objective)
    assert result.design[0] >= 0.0
    assert result.design[0] <= 1.0


def test_optimization_objective_gradient_through_c1_projection():
    from cross_layout_morphing.geometry.quality import PatchSeam

    span = np.linspace(0.0, 1.0, 5)
    curve = np.linspace(0.0, 1.0, 5)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")

    def make_joined_aircraft(left_sweep, right_sweep, twist):
        left = np.stack(
            (
                left_sweep * span_mesh + curve_mesh,
                span_mesh,
                twist * span_mesh * curve_mesh,
            ),
            axis=-1,
        )
        right = np.stack(
            (
                1.2 + right_sweep * span_mesh + curve_mesh,
                1.0 + span_mesh,
                twist * span_mesh * curve_mesh,
            ),
            axis=-1,
        )
        return AircraftGeometry({
            "left": SurfacePatch(
                "left", "wing", SectionedSurface(span, curve, left)
            ),
            "right": SurfacePatch(
                "right", "wing", SectionedSurface(span, curve, right)
            ),
        })

    aircraft_a = make_joined_aircraft(0.2, 0.3, 0.01)
    aircraft_b = make_joined_aircraft(0.24, 0.32, 0.05)
    seams = {
        "center_joint": PatchSeam(
            "center_joint", "left", "span_end", "right", "span_start"
        )
    }

    def aerodynamic_objective(lattice, design):
        return (
            jnp.mean(lattice.XC**2)
            + 0.02 * jnp.mean(lattice.ZC**2)
            + 0.001 * design[0] ** 2
        )

    problem = MorphOptimizationProblem(
        aircraft_a,
        aircraft_b,
        aerodynamic_objective,
        seams=seams,
        project_c1=True,
        c1_penalty_weight=1.0,
        projection_penalty_weight=0.1,
        length_scale=2.0,
    )

    def objective(design):
        return problem.objective(design, xp=jnp)

    design = jnp.asarray([0.41])
    automatic = jax.jit(jax.grad(objective))(design)
    step = 1.0e-3
    direction = jnp.asarray([step])
    finite_difference = (
        objective(design + direction) - objective(design - direction)
    ) / (2.0 * step)
    np.testing.assert_allclose(
        np.asarray(automatic[0]),
        np.asarray(finite_difference),
        rtol=5.0e-3,
        atol=5.0e-4,
    )


def test_native_vlm_objective_adapter_preserves_array_namespace_gradients():
    from cross_layout_morphing.adapters.rcaide_vlm_objective import (
        make_native_rcaide_vlm_objective,
    )

    aircraft_a = make_aircraft(0.08, 0.01)
    aircraft_b = make_aircraft(0.24, 0.08)

    class FakeData(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError as error:
                raise AttributeError(name) from error

        def __setattr__(self, name, value):
            self[name] = value

    def fake_vlm(conditions, settings, geometry, VD):
        del conditions, settings
        cl = jnp.mean(VD.XC) / geometry.reference_area
        cdi = jnp.mean(VD.normals[:, 2] ** 2)
        cm = jnp.sum(VD.XC * VD.ZC) / geometry.reference_area
        return type("FakeResults", (), {
            "CLift": jnp.reshape(cl, (1, 1)),
            "CDrag_induced": jnp.reshape(cdi, (1, 1)),
            "CM": jnp.reshape(cm, (1, 1)),
        })()

    native_objective = make_native_rcaide_vlm_objective(
        patch_ids=aircraft_a.patch_ids,
        center_of_gravity_a=np.asarray([0.0, 0.0, 0.0]),
        center_of_gravity_b=np.asarray([0.1, 0.0, 0.02]),
        conditions=object(),
        settings=object(),
        scalarizer=lambda results, design: (
            results.CDrag_induced[0, 0] - 0.1 * results.CLift[0, 0]
            + 0.01 * design[0] ** 2
        ),
        Data=FakeData,
        vlm_solver=fake_vlm,
        array_namespace=lambda *values: jnp,
    )
    problem = MorphOptimizationProblem(
        aircraft_a,
        aircraft_b,
        native_objective,
        enforce_c0=False,
    )

    def objective(design):
        return problem.objective(design, xp=jnp)

    design = jnp.asarray([0.43])
    automatic = jax.jit(jax.grad(objective))(design)
    step = 1.0e-3
    direction = jnp.asarray([step])
    finite_difference = (
        objective(design + direction) - objective(design - direction)
    ) / (2.0 * step)
    assert np.isfinite(np.asarray(automatic[0]))
    np.testing.assert_allclose(
        np.asarray(automatic[0]),
        np.asarray(finite_difference),
        rtol=4.0e-3,
        atol=4.0e-5,
    )


def test_dynamic_c1_seam_scales_are_differentiable_in_optimizer():
    from cross_layout_morphing.geometry.quality import PatchSeam

    span = np.linspace(0.0, 1.0, 5)
    curve = np.linspace(0.0, 1.0, 5)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")

    def make_joined_aircraft(left_sweep, right_sweep, twist):
        left = np.stack(
            (
                left_sweep * span_mesh + curve_mesh,
                span_mesh,
                twist * span_mesh * curve_mesh,
            ),
            axis=-1,
        )
        right = np.stack(
            (
                1.2 + right_sweep * span_mesh + curve_mesh,
                1.0 + span_mesh,
                twist * span_mesh * curve_mesh,
            ),
            axis=-1,
        )
        return AircraftGeometry({
            "left": SurfacePatch(
                "left", "wing", SectionedSurface(span, curve, left)
            ),
            "right": SurfacePatch(
                "right", "wing", SectionedSurface(span, curve, right)
            ),
        })

    aircraft_a = make_joined_aircraft(0.2, 0.3, 0.01)
    aircraft_b = make_joined_aircraft(0.24, 0.32, 0.05)
    seams = {
        "center_joint": PatchSeam(
            "center_joint", "left", "span_end", "right", "span_start"
        )
    }

    def scale_provider(alpha, xp):
        return {
            "center_joint": (
                1.0 + 0.2 * alpha,
                1.0 / (1.0 + 0.1 * alpha),
            )
        }

    def aerodynamic_objective(lattice, design):
        return (
            jnp.mean(lattice.XC**2)
            + 0.03 * jnp.mean(lattice.ZC**2)
            + 0.002 * design[0] ** 2
        )

    problem = MorphOptimizationProblem(
        aircraft_a,
        aircraft_b,
        aerodynamic_objective,
        seams=seams,
        seam_scale_provider=scale_provider,
        project_c1=True,
        projection_penalty_weight=0.2,
        length_scale=2.0,
    )

    def objective(design):
        return problem.objective(design, xp=jnp)

    design = jnp.asarray([0.47])
    automatic = jax.jit(jax.grad(objective))(design)
    step = 1.0e-3
    direction = jnp.asarray([step])
    finite_difference = (
        objective(design + direction) - objective(design - direction)
    ) / (2.0 * step)
    assert np.isfinite(np.asarray(automatic[0]))
    np.testing.assert_allclose(
        np.asarray(automatic[0]),
        np.asarray(finite_difference),
        rtol=5.0e-3,
        atol=5.0e-4,
    )


def test_native_vlm_objective_groups_full_vehicle_surfaces_and_differentiates_reference_geometry():
    from cross_layout_morphing.adapters import make_native_rcaide_vlm_objective

    span = np.linspace(0.0, 1.0, 3)
    curve = np.linspace(0.0, 1.0, 4)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")

    def surface(y_sign=1.0, y_offset=0.0, z_scale=0.0):
        return SectionedSurface(
            span,
            curve,
            np.stack(
                (
                    curve_mesh + 0.2 * span_mesh,
                    y_sign * span_mesh + y_offset,
                    z_scale * span_mesh * curve_mesh,
                ),
                axis=-1,
            ),
        )

    vertical_surface = SectionedSurface(
        span,
        curve,
        np.stack(
            (
                curve_mesh + 0.2 * span_mesh,
                0.2 * curve_mesh,
                span_mesh,
            ),
            axis=-1,
        ),
    )
    geometry = AircraftGeometry({
        "wing:main:positive": SurfacePatch(
            "wing:main:positive", "wing", surface(),
            component_id="wing:main", side="positive", symmetric=True,
        ),
        "wing:main:negative": SurfacePatch(
            "wing:main:negative", "wing", surface(-1.0),
            component_id="wing:main", side="negative", symmetric=True,
        ),
        "wing:vertical": SurfacePatch(
            "wing:vertical", "vertical_tail", vertical_surface,
            component_id="wing:vertical", side="positive",
        ),
        "fuselage:positive": SurfacePatch(
            "fuselage:positive", "fuselage_vlm_surface", surface(y_offset=1.0),
            component_id="fuselage:body", side="positive", symmetric=True,
        ),
        "fuselage:negative": SurfacePatch(
            "fuselage:negative", "fuselage_vlm_surface", surface(-1.0, -1.0),
            component_id="fuselage:body", side="negative", symmetric=True,
        ),
    })
    order = (
        "wing:main:positive",
        "wing:main:negative",
        "wing:vertical",
        "fuselage:positive",
        "fuselage:negative",
    )
    distribution = sectioned_aircraft_to_vlm_distribution(
        geometry, patch_order=order, xp=jnp
    )

    class FakeData(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError as error:
                raise AttributeError(name) from error

        def __setattr__(self, name, value):
            self[name] = value

    def fake_vlm(conditions, settings, solver_geometry, VD):
        del conditions, settings
        assert tuple(solver_geometry.wings.keys()) == (
            "wing:main",
            "wing:vertical",
        )
        assert solver_geometry.wings["wing:main"].xz_plane_symmetric is True
        assert solver_geometry.wings["wing:vertical"].xz_plane_symmetric is False
        np.testing.assert_allclose(
            np.asarray(solver_geometry.wings["wing:main"].areas.reference),
            np.asarray(VD.wing_areas[0, 0] + VD.wing_areas[0, 1]),
        )
        np.testing.assert_allclose(
            np.asarray(solver_geometry.wings["wing:vertical"].areas.reference),
            np.asarray(VD.wing_areas[0, 2]),
        )
        assert tuple(solver_geometry.fuselages.keys()) == ()
        cl = jnp.mean(VD.XC) / solver_geometry.reference_area
        return type("FakeResults", (), {
            "CLift": jnp.reshape(cl, (1, 1)),
        })()

    def reference_geometry(design, xp, distribution):
        del distribution
        area = 10.0 + design[0]
        span_value = 5.0 + 0.5 * design[0]
        return area, span_value, area / span_value

    objective = make_native_rcaide_vlm_objective(
        patch_ids=order,
        aircraft_geometry=geometry,
        center_of_gravity_a=np.zeros(3),
        center_of_gravity_b=np.array([0.1, 0.0, 0.02]),
        conditions=object(),
        settings=object(),
        scalarizer=lambda results, design: results.CLift[0, 0] + 0.01 * design[0] ** 2,
        reference_geometry_provider=reference_geometry,
        Data=FakeData,
        vlm_solver=fake_vlm,
        array_namespace=lambda *values: jnp,
    )
    design = jnp.asarray([0.4])
    automatic = jax.grad(lambda value: objective(distribution, value))(design)
    step = 1.0e-3
    direction = jnp.asarray([step])
    finite_difference = (
        objective(distribution, design + direction)
        - objective(distribution, design - direction)
    ) / (2.0 * step)
    np.testing.assert_allclose(
        np.asarray(automatic[0]),
        np.asarray(finite_difference),
        rtol=3.0e-3,
        atol=3.0e-5,
    )


def test_optimizer_preserves_explicit_native_patch_order():
    aircraft_a = make_aircraft(0.08, 0.01)
    aircraft_b = make_aircraft(0.24, 0.08)
    order = tuple(reversed(aircraft_a.patch_ids))
    problem = MorphOptimizationProblem(
        aircraft_a,
        aircraft_b,
        lambda lattice, design: lattice.XC[0, 0] + 0.0 * design[0],
        patch_order=order,
        enforce_c0=False,
    )
    assert problem.patch_order == order
    expected_points = morph_aircraft_points(
        aircraft_a, aircraft_b, 0.5, xp=jnp
    )
    expected = sectioned_aircraft_to_vlm_distribution(
        aircraft_a, expected_points, patch_order=order, xp=jnp
    )
    actual = problem.objective_components(
        jnp.asarray([0.5]), xp=jnp
    )
    np.testing.assert_allclose(
        np.asarray(actual["aerodynamic"]),
        np.asarray(expected.XC[0, 0]),
    )
    assert np.all(np.isfinite(np.asarray(expected.XC)))


def test_alpha_dependent_shape_mode_provider_is_differentiable():
    aircraft_a = make_aircraft(0.08, 0.01)
    aircraft_b = make_aircraft(0.24, 0.08)
    surface = aircraft_a.patches["wing"].surface
    span_mesh, curve_mesh = np.meshgrid(
        surface.span_eta, surface.curve_eta, indexing="ij"
    )
    source_mode = np.zeros_like(surface.points)
    target_mode = np.zeros_like(surface.points)
    source_mode[:, :, 2] = 0.025 * span_mesh * curve_mesh
    target_mode[:, :, 2] = 0.075 * span_mesh * curve_mesh

    def dynamic_basis(alpha, xp):
        mode = (
            (1.0 - alpha) * xp.asarray(source_mode)
            + alpha * xp.asarray(target_mode)
        )
        return {"wing": mode[None, :, :, :]}

    def aerodynamic_objective(lattice, design):
        return (
            jnp.mean(lattice.XC**2)
            + 0.6 * jnp.mean(lattice.ZC**2)
            + 0.03 * design[1] ** 2
        )

    problem = MorphOptimizationProblem(
        aircraft_a,
        aircraft_b,
        aerodynamic_objective,
        shape_mode_provider=dynamic_basis,
        n_shape_modes=1,
        coefficient_bounds=(-0.3, 0.3),
        shape_regularization_weight=0.01,
        enforce_c0=False,
    )
    design = jnp.asarray([0.43, 0.12])
    automatic = jax.jit(jax.grad(
        lambda value: problem.objective(value, xp=jnp)
    ))(design)
    finite = []
    for index in range(2):
        direction = jnp.zeros((2,)).at[index].set(1.e-3)
        finite.append(
            (problem.objective(design + direction, xp=jnp)
             - problem.objective(design - direction, xp=jnp)) / 2.e-3
        )
    np.testing.assert_allclose(
        np.asarray(automatic), np.asarray(finite), rtol=4.e-3, atol=4.e-5
    )
    assert problem.design_size == 2


def test_dynamic_shape_mode_provider_validates_patch_basis_shapes():
    aircraft_a = make_aircraft(0.08, 0.01)
    aircraft_b = make_aircraft(0.24, 0.08)
    problem = MorphOptimizationProblem(
        aircraft_a,
        aircraft_b,
        lambda lattice, design: jnp.mean(lattice.XC),
        shape_mode_provider=lambda alpha, xp: {},
        n_shape_modes=1,
        enforce_c0=False,
    )
    with pytest.raises(ValueError, match="one basis for every patch"):
        problem.geometry_points(jnp.asarray([0.4, 0.1]), xp=jnp)


def test_flight_alpha_is_an_independent_bounded_design_variable():
    aircraft_a = make_aircraft(0.08, 0.01)
    aircraft_b = make_aircraft(0.24, 0.08)
    surface = aircraft_a.patches["wing"].surface
    span_mesh, curve_mesh = np.meshgrid(
        surface.span_eta, surface.curve_eta, indexing="ij"
    )
    mode = np.zeros((1,) + surface.points.shape)
    mode[0, :, :, 2] = 0.06 * span_mesh * curve_mesh

    def aerodynamic_objective(lattice, design):
        return (
            (jnp.mean(lattice.XC) - 0.43) ** 2
            + (design[1] - 0.075) ** 2
            + 0.5 * (design[2] - 0.12) ** 2
            + 0.01 * jnp.mean(lattice.ZC)
        )

    problem = MorphOptimizationProblem(
        aircraft_a,
        aircraft_b,
        aerodynamic_objective,
        shape_modes={"wing": mode},
        initial_alpha=0.4,
        alpha_bounds=(0.0, 1.0),
        flight_alpha_bounds=(np.deg2rad(-3.0), np.deg2rad(12.0)),
        initial_flight_alpha=0.02,
        coefficient_bounds=(-0.3, 0.3),
        enforce_c0=False,
    )
    assert problem.has_flight_alpha
    assert problem.flight_alpha_index == 1
    assert problem.shape_coefficient_start == 2
    np.testing.assert_allclose(problem.initial_design, [0.4, 0.02, 0.0])
    np.testing.assert_allclose(
        problem.lower_bounds,
        [0.0, np.deg2rad(-3.0), -0.3],
    )
    np.testing.assert_allclose(
        problem.upper_bounds,
        [1.0, np.deg2rad(12.0), 0.3],
    )

    design = jnp.asarray([0.37, 0.06, 0.1])
    objective = lambda value: problem.objective(value, xp=jnp)
    automatic = jax.jit(jax.grad(objective))(design)
    step = 1.0e-4
    finite = []
    for index in range(3):
        direction = jnp.zeros((3,)).at[index].set(step)
        finite.append(
            float((objective(design + direction) - objective(design - direction)) / (2.0 * step))
        )
    np.testing.assert_allclose(
        np.asarray(automatic), np.asarray(finite), rtol=4.0e-3, atol=4.0e-5
    )


def test_bounded_optimizer_can_target_flight_alpha_and_shape_mode_separately():
    aircraft_a = make_aircraft(0.08, 0.01)
    aircraft_b = make_aircraft(0.24, 0.08)
    surface = aircraft_a.patches["wing"].surface
    mode = np.zeros((1,) + surface.points.shape)
    mode[0, :, :, 2] = 0.04 * surface.span_eta[:, None] * surface.curve_eta[None, :]

    def aerodynamic_objective(lattice, design):
        del lattice
        return (design[1] - 0.08) ** 2 + 2.0 * (design[2] - 0.12) ** 2

    problem = MorphOptimizationProblem(
        aircraft_a,
        aircraft_b,
        aerodynamic_objective,
        shape_modes={"wing": mode},
        initial_alpha=0.35,
        initial_flight_alpha=0.0,
        flight_alpha_bounds=(-0.1, 0.2),
        coefficient_bounds=(-0.3, 0.3),
        enforce_c0=False,
    )
    result = problem.minimize(
        max_iterations=350,
        learning_rate=0.025,
        gradient_tolerance=1.0e-7,
    )
    assert result.converged
    assert result.design[0] == pytest.approx(0.35, abs=1.0e-8)
    assert result.design[1] == pytest.approx(0.08, abs=2.0e-4)
    assert result.design[2] == pytest.approx(0.12, abs=2.0e-4)


@pytest.mark.parametrize("bounds,initial", [
    ((0.1, -0.1), 0.0),
    ((-0.1, 0.1), 0.2),
    ((-np.inf, 0.1), 0.0),
])
def test_flight_alpha_bounds_are_validated(bounds, initial):
    aircraft = make_aircraft(0.08, 0.01)
    with pytest.raises(ValueError, match="flight_alpha_bounds|initial_flight_alpha"):
        MorphOptimizationProblem(
            aircraft,
            aircraft,
            lambda lattice, design: jnp.asarray(0.0),
            flight_alpha_bounds=bounds,
            initial_flight_alpha=initial,
            enforce_c0=False,
        )
