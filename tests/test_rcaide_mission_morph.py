from types import FunctionType, MethodType, SimpleNamespace
from dataclasses import replace

import numpy as np
import pytest

import cross_layout_morphing.adapters.rcaide_mission_morph as mission_morph
from cross_layout_morphing.adapters.rcaide_mission_morph import (
    MorphedControlSurfaceMode,
    build_morphed_vlm_distribution,
    build_morphed_vlm_geometry_proxy,
    install_morphed_vlm_on_mission,
    make_morphed_vlm_compute,
)
from cross_layout_morphing.geometry.aircraft import AircraftGeometry
from cross_layout_morphing.geometry.sections import SectionedSurface
from cross_layout_morphing.reference_cases.whole_vehicle_transition import (
    align_737_bwb_whole_vehicle,
    whole_vehicle_vlm_patch_order,
)
from tests.test_whole_vehicle_transition import inventory


def _pair():
    def valid_inventory(is_bwb):
        original = inventory(is_bwb)
        patches = {}
        for patch_id, patch in original.patches.items():
            if patch.role == "vertical_tail":
                eta = patch.surface.span_eta
                curve = patch.surface.curve_eta
                span, chord = np.meshgrid(eta, curve, indexing="ij")
                sign = 1.0 if patch.side != "negative" else -1.0
                offset = float(np.mean(np.abs(patch.surface.points[:, :, 1])))
                points = np.stack(
                    (chord + 1.0, sign * (offset + 0.1 * span), span + 0.1 * chord),
                    axis=-1,
                )
                patch = replace(
                    patch,
                    surface=SectionedSurface(eta, curve, points, patch.surface.name),
                )
            patches[patch_id] = patch
        return AircraftGeometry(patches, name=original.name)
    return align_737_bwb_whole_vehicle(valid_inventory(False), valid_inventory(True))


def _vehicle():
    return SimpleNamespace(
        reference_area=120.0,
        reference_span=35.0,
        reference_chord=4.0,
        mass_properties=SimpleNamespace(center_of_gravity=np.array([[12.0, 0.0, 0.2]])),
        networks=[],
    )


def _distribution(pair):
    result = build_morphed_vlm_distribution(
        pair, 0.5, n_cases=3, patch_order=whole_vehicle_vlm_patch_order()
    )
    # Synthetic unit-test surfaces are not all oriented like real aircraft;
    # supply physically positive strip areas to test component grouping only.
    result["wing_areas"] = np.array([[1., 1., 2., 2., 3., 4., 4., 5., 5.]])
    return result


def _native_vlm_stub(conditions, settings, geometry, VD=None):
    return conditions, settings, geometry, VD


def _native_compute_stub(conditions, settings, vehicle):
    return VLM(conditions, settings, vehicle)


def _solver_factory(native_vlm):
    def solver(conditions, settings, geometry, VD=None):
        return native_vlm(conditions, settings, geometry, VD=VD)
    return solver


def test_morphed_distribution_contains_activation_per_native_panel():
    pair = _pair()
    distribution = build_morphed_vlm_distribution(
        pair, 0.5, n_cases=3, patch_order=whole_vehicle_vlm_patch_order()
    )
    assert distribution.n_w == 9
    assert distribution.n_cp == 81
    assert distribution.panel_activation.shape == (81,)
    assert distribution.patch_ids == whole_vehicle_vlm_patch_order()
    for index, patch_id in enumerate(distribution.patch_ids):
        count = int(distribution.n_sw[0, index] * distribution.n_cw[0, index])
        values = distribution.panel_activation[
            sum(int(distribution.n_sw[0, j] * distribution.n_cw[0, j])
                for j in range(index)):
            sum(int(distribution.n_sw[0, j] * distribution.n_cw[0, j])
                for j in range(index + 1))
        ]
        assert values.size == count
        np.testing.assert_allclose(
            values, distribution.patch_activation_weights[patch_id], rtol=0.0, atol=1.0e-12
        )


def test_geometry_proxy_groups_wing_components_and_excludes_fuselage_plane():
    pair = _pair()
    distribution = _distribution(pair)
    proxy = build_morphed_vlm_geometry_proxy(
        _vehicle(), pair.source, distribution
    )
    assert tuple(proxy.wings) == (
        "main", "horizontal_tail", "central_fin", "twin_fin"
    )
    assert proxy.reference_area == pytest.approx(120.0)
    assert proxy.reference_span == pytest.approx(35.0)
    assert proxy.reference_chord == pytest.approx(4.0)
    assert proxy.wings["main"].areas.reference == pytest.approx(2.0)
    assert proxy.wings["horizontal_tail"].areas.reference == pytest.approx(4.0)
    assert proxy.wings["central_fin"].areas.reference == pytest.approx(3.0)
    assert proxy.wings["twin_fin"].areas.reference == pytest.approx(8.0)
    assert proxy.wings["main"].xz_plane_symmetric is True
    assert proxy.wings["central_fin"].xz_plane_symmetric is False
    np.testing.assert_allclose(proxy.mass_properties.center_of_gravity, [[12., 0., .2]])


def test_geometry_proxy_rejects_nonpositive_component_area():
    pair = _pair()
    distribution = _distribution(pair)
    distribution["wing_areas"][0, 4] = 0.0
    with pytest.raises(ValueError, match="positive reference area"):
        build_morphed_vlm_geometry_proxy(_vehicle(), pair.source, distribution)


def test_native_compute_is_cloned_with_activation_aware_morphed_distribution():
    pair = _pair()
    distribution = _distribution(pair)
    native_compute = FunctionType(
        _native_compute_stub.__code__, {"VLM": _native_vlm_stub}
    )
    compute = make_morphed_vlm_compute(
        native_compute, pair.source, distribution,
        vlm_solver_factory=_solver_factory,
    )
    result = compute("conditions", "settings", _vehicle())
    conditions, settings, proxy, used_distribution = result
    assert conditions == "conditions"
    assert settings == "settings"
    assert tuple(proxy.wings) == ("main", "horizontal_tail", "central_fin", "twin_fin")
    assert used_distribution is distribution
    assert used_distribution.panel_activation.shape == (81,)


def test_installer_redirects_native_mission_aerodynamics_without_surrogates():
    pair = _pair()
    native_compute = FunctionType(
        _native_compute_stub.__code__, {"VLM": _native_vlm_stub}
    )
    aero = SimpleNamespace()
    aero.settings = SimpleNamespace(
        use_surrogate=True,
        use_VORLAX_matrix_calculation=False,
    )
    aero.process = SimpleNamespace(
        compute=SimpleNamespace(
            lift=SimpleNamespace(inviscid_wings=None)
        )
    )

    def initialize(vehicle):
        del vehicle
        aero.process.compute.lift.inviscid_wings = native_compute
        aero.vortex_distribution = {"native": True}

    aero.initialize = initialize
    segment = SimpleNamespace(
        analyses=SimpleNamespace(aerodynamics=aero),
        state=SimpleNamespace(
            numerics=SimpleNamespace(number_of_control_points=3)
        ),
    )
    mission = SimpleNamespace(segments={"cruise": segment})
    installation = install_morphed_vlm_on_mission(
        mission, pair, 0.5, patch_order=whole_vehicle_vlm_patch_order(),
        patch_stability=False, vlm_solver_factory=_solver_factory,
    )
    assert aero.settings.use_surrogate is False
    aero.initialize(_vehicle())
    assert aero.vortex_distribution["panel_activation"].shape == (81,)
    result = aero.process.compute.lift.inviscid_wings(
        "conditions", "settings", _vehicle()
    )
    assert tuple(result[2].wings) == (
        "main", "horizontal_tail", "central_fin", "twin_fin"
    )
    assert result[3] is aero.vortex_distribution
    assert installation.aerodynamic_vlm_calls == 1
    assert installation.stability_vlm_calls == 0
    assert installation.aerodynamic_analysis_count == 1


def test_distribution_rejects_invalid_morph_fraction_and_patch_order():
    pair = _pair()
    with pytest.raises(ValueError, match="morph_fraction"):
        build_morphed_vlm_distribution(pair, 1.1)
    with pytest.raises(ValueError, match="patch_order"):
        build_morphed_vlm_distribution(pair, .5, patch_order=("main:positive",))


def _native_pitching_moment_slope_stub(*args, **kwargs):
    return 0.0, 0.0


def _native_neutral_point_stub(stability, vehicle):
    del stability
    VLM("stability-conditions", "stability-settings", vehicle)
    vehicle.neutral_point = 9.5


def _native_stability_initialize_stub(self, vehicle):
    compute_neutral_point(self, vehicle)


def test_installer_redirects_native_stability_neutral_point_to_morphed_lattice():
    pair = _pair()
    native_compute_np = FunctionType(
        _native_neutral_point_stub.__code__,
        {
            "VLM": _native_vlm_stub,
            "pitching_moment_slope": _native_pitching_moment_slope_stub,
        },
    )
    native_initialize = FunctionType(
        _native_stability_initialize_stub.__code__,
        {"compute_neutral_point": native_compute_np},
    )

    stability = SimpleNamespace(
        settings=SimpleNamespace(
            compute_neutral_point=True,
            fuselage_correction=True,
            model_fuselage=True,
            use_VORLAX_matrix_calculation=False,
        ),
    )
    stability.initialize = MethodType(native_initialize, stability)
    aero = SimpleNamespace(
        settings=SimpleNamespace(
            use_surrogate=True,
            use_VORLAX_matrix_calculation=False,
        ),
        process=SimpleNamespace(
            compute=SimpleNamespace(lift=SimpleNamespace(inviscid_wings=None))
        ),
    )

    def initialize_aero(vehicle):
        del vehicle
        aero.process.compute.lift.inviscid_wings = FunctionType(
            _native_compute_stub.__code__, {"VLM": _native_vlm_stub}
        )

    aero.initialize = initialize_aero
    segment = SimpleNamespace(
        analyses=SimpleNamespace(aerodynamics=aero, stability=stability),
        state=SimpleNamespace(numerics=SimpleNamespace(number_of_control_points=3)),
    )
    mission = SimpleNamespace(segments={"climb": segment})
    elevator_mode = MorphedControlSurfaceMode(
        "elevator", _fake_control_basis(pair.source),
        "horizontal_stabilizer", "elevator", "main_wing", "elevator",
    )
    installation = install_morphed_vlm_on_mission(
        mission, pair, 0.5,
        patch_order=whole_vehicle_vlm_patch_order(),
        vlm_solver_factory=_solver_factory,
        control_surface_modes={"elevator": elevator_mode},
    )
    aero.initialize(_vehicle())
    vehicle = _vehicle()
    stability.initialize(vehicle)
    assert vehicle.neutral_point == pytest.approx(9.5)
    assert installation.stability_analysis_count == 1
    assert installation.stability_vlm_calls == 1
    assert installation.aerodynamic_vlm_calls == 0
    assert installation.control_command_history == ()



def _fake_control_basis(geometry):
    class Basis:
        patch_ids = geometry.patch_ids

        def __call__(self, alpha, xp):
            del alpha
            return {
                patch_id: xp.broadcast_to(
                    xp.asarray([1.0, 0.0, 0.0]),
                    (1,) + geometry.patches[patch_id].surface.points.shape,
                )
                for patch_id in self.patch_ids
            }
    return Basis()


def _vehicle_with_elevators(source_deflection=0.03, target_deflection=-0.02):
    vehicle = _vehicle()
    vehicle.wings = [
        SimpleNamespace(
            tag="horizontal_stabilizer",
            control_surfaces=[
                SimpleNamespace(tag="elevator", deflection=source_deflection)
            ],
        ),
        SimpleNamespace(
            tag="main_wing",
            control_surfaces=[
                SimpleNamespace(tag="elevator", deflection=target_deflection)
            ],
        ),
    ]
    return vehicle


def test_morphed_control_mode_reads_source_and_target_endpoint_commands():
    pair = _pair()
    mode = MorphedControlSurfaceMode(
        name="elevator",
        basis=_fake_control_basis(pair.source),
        source_wing_tag="horizontal_stabilizer",
        source_surface_tag="elevator",
        target_wing_tag="main_wing",
        target_surface_tag="elevator",
    )
    vehicle = _vehicle_with_elevators()
    assert mode.command_from_vehicle(vehicle, 0.5) == pytest.approx(0.03)
    assert mode.command_from_vehicle(vehicle, 1.0) == pytest.approx(-0.02)


def test_morphed_distribution_applies_control_surface_displacement_basis():
    pair = _pair()
    order = whole_vehicle_vlm_patch_order()
    base = build_morphed_vlm_distribution(
        pair, 0.5, n_cases=3, patch_order=order
    )
    mode = MorphedControlSurfaceMode(
        name="elevator",
        basis=_fake_control_basis(pair.source),
        source_wing_tag="horizontal_stabilizer",
        source_surface_tag="elevator",
        target_wing_tag="main_wing",
        target_surface_tag="elevator",
    )
    moved = build_morphed_vlm_distribution(
        pair, 0.5, n_cases=3, patch_order=order,
        control_surface_modes={"elevator": mode},
        control_commands={"elevator": 0.1},
    )
    assert moved.control_surface_commands["elevator"] == pytest.approx(0.1)
    assert np.max(np.abs(moved.X - base.X)) > 0.05


def test_native_compute_rebuilds_morphed_lattice_at_each_control_command(monkeypatch):
    pair = _pair()
    order = whole_vehicle_vlm_patch_order()
    distribution = _distribution(pair)
    mode = MorphedControlSurfaceMode(
        name="elevator",
        basis=_fake_control_basis(pair.source),
        source_wing_tag="horizontal_stabilizer",
        source_surface_tag="elevator",
        target_wing_tag="main_wing",
        target_surface_tag="elevator",
    )
    monkeypatch.setattr(
        mission_morph,
        "build_morphed_vlm_geometry_proxy",
        lambda vehicle, geometry, current_distribution: SimpleNamespace(
            reference_area=vehicle.reference_area,
            wings={},
        ),
    )
    native_compute = FunctionType(
        _native_compute_stub.__code__, {"VLM": _native_vlm_stub}
    )
    command_history = []
    compute = make_morphed_vlm_compute(
        native_compute,
        pair.source,
        distribution,
        vlm_solver_factory=_solver_factory,
        transition=pair,
        morph_fraction=0.5,
        control_surface_modes={"elevator": mode},
        command_history=command_history,
    )
    vehicle = _vehicle_with_elevators(source_deflection=0.02)
    first = compute("conditions", "settings", vehicle)[3]
    vehicle.wings[0].control_surfaces[0].deflection = 0.07
    second = compute("conditions", "settings", vehicle)[3]
    assert first.control_surface_commands["elevator"] == pytest.approx(0.02)
    assert second.control_surface_commands["elevator"] == pytest.approx(0.07)
    assert np.max(np.abs(second.X - first.X)) > 0.04
    assert [item["elevator"] for item in command_history] == pytest.approx([0.02, 0.07])



def test_dynamic_stability_distribution_keeps_full_canonical_patch_order():
    pair = _pair()
    order = whole_vehicle_vlm_patch_order()
    roles = (
        "wing", "blended_wing_body", "horizontal_tail",
        "vertical_tail", "vertical_wing", "centerbody",
    )
    mode = MorphedControlSurfaceMode(
        name="elevator",
        basis=_fake_control_basis(pair.source),
        source_wing_tag="horizontal_stabilizer",
        source_surface_tag="elevator",
        target_wing_tag="main_wing",
        target_surface_tag="elevator",
    )
    base = build_morphed_vlm_distribution(
        pair, 0.5, n_cases=2, patch_order=order, include_roles=roles
    )
    assert tuple(base.canonical_patch_order) == order
    assert tuple(base.patch_ids) != order
    vehicle = _vehicle_with_elevators(source_deflection=0.04)
    moved = mission_morph._distribution_for_vehicle(
        pair, 0.5, base, vehicle, {"elevator": mode}
    )
    assert tuple(moved.canonical_patch_order) == order
    assert tuple(moved.patch_ids) == tuple(base.patch_ids)
    assert moved.control_surface_commands["elevator"] == pytest.approx(0.04)



def _native_state_compute_with_control_probe(state, settings, vehicle):
    baseline = VLM(state.conditions, settings, vehicle)
    source_elevator = vehicle.wings[0].control_surfaces[0]
    original = source_elevator.deflection
    source_elevator.deflection = original + 0.01
    synthetic_conditions = SimpleNamespace(
        control_surfaces=SimpleNamespace(
            elevator=SimpleNamespace(deflection=np.zeros((3, 1)))
        )
    )
    probe = VLM(synthetic_conditions, settings, vehicle)
    source_elevator.deflection = original
    return baseline, probe


def test_morphed_control_mode_reads_segment_assigned_unknown_from_conditions():
    pair = _pair()
    mode = MorphedControlSurfaceMode(
        "elevator", _fake_control_basis(pair.source),
        "horizontal_stabilizer", "elevator", "main_wing", "elevator",
    )
    conditions = SimpleNamespace(
        control_surfaces=SimpleNamespace(
            elevator=SimpleNamespace(deflection=np.full((3, 1), 0.08))
        )
    )
    assert mode.command_from_conditions(conditions, 0.5) == pytest.approx(0.08)
    conditions.control_surfaces.elevator.deflection = np.array([[0.0], [0.02], [0.04]])
    with pytest.raises(NotImplementedError, match="segment-constant"):
        mode.command_from_conditions(conditions, 0.5)


def test_native_compute_uses_mission_unknown_then_vehicle_control_probe(monkeypatch):
    pair = _pair()
    distribution = _distribution(pair)
    mode = MorphedControlSurfaceMode(
        "elevator", _fake_control_basis(pair.source),
        "horizontal_stabilizer", "elevator", "main_wing", "elevator",
    )
    monkeypatch.setattr(
        mission_morph,
        "build_morphed_vlm_geometry_proxy",
        lambda vehicle, geometry, current_distribution: SimpleNamespace(
            reference_area=vehicle.reference_area,
            wings={},
        ),
    )
    command_history = []
    native_compute = FunctionType(
        _native_state_compute_with_control_probe.__code__,
        {"VLM": _native_vlm_stub, "SimpleNamespace": SimpleNamespace, "np": np},
    )
    compute = make_morphed_vlm_compute(
        native_compute,
        pair.source,
        distribution,
        vlm_solver_factory=_solver_factory,
        transition=pair,
        morph_fraction=0.5,
        control_surface_modes={"elevator": mode},
        command_history=command_history,
    )
    vehicle = _vehicle_with_elevators(source_deflection=0.02)
    conditions = SimpleNamespace(
        control_surfaces=SimpleNamespace(
            elevator=SimpleNamespace(deflection=np.full((3, 1), 0.08))
        )
    )
    baseline, probe = compute(
        SimpleNamespace(conditions=conditions), "settings", vehicle
    )
    assert baseline[3].control_surface_commands["elevator"] == pytest.approx(0.08)
    assert probe[3].control_surface_commands["elevator"] == pytest.approx(0.03)
    assert [item["__primary_conditions__"] for item in command_history] == [1.0, 0.0]


def test_nodewise_commands_create_distinct_lattice_rows():
    pair = _pair()
    mode = MorphedControlSurfaceMode(
        "elevator", _fake_control_basis(pair.source),
        "horizontal_stabilizer", "elevator", "main_wing", "elevator",
    )
    base = _distribution(pair)
    vehicle = _vehicle_with_elevators(source_deflection=0.0)
    values = np.array([0.0, 1.0e-8, 0.04])
    moved = mission_morph._distribution_for_vehicle(
        pair, 0.5, base, vehicle, {"elevator": mode}, {"elevator": values}
    )
    assert moved.case_dependent_geometry
    np.testing.assert_array_equal(moved.control_surface_command_histories["elevator"], values)
    for i, value in enumerate(values):
        expected = mission_morph._distribution_for_vehicle(
            pair, 0.5, {**base, "n_cases": 1}, vehicle,
            {"elevator": mode}, {"elevator": float(value)}
        )
        np.testing.assert_array_equal(moved.X[i], expected.X[0])
    assert np.max(np.abs(moved.X[1] - moved.X[0])) > 0
    assert np.max(np.abs(moved.X[2] - moved.X[0])) > 0.01
    np.testing.assert_array_equal(moved.panel_activation, base.panel_activation)
