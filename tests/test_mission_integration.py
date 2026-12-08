"""End-to-end Sequential_Segments smoke test with the pinned RCAIDE VLM."""

from __future__ import annotations

import importlib
import os

import numpy as np
import pytest

try:
    import RCAIDE
except ImportError:
    if os.environ.get("RCAIDE_MISSION_TEST_REQUIRED") == "1":
        raise
    pytest.skip("the optional full RCAIDE installation is not available", allow_module_level=True)

from cross_layout_morphing import (
    attach_section_layouts_to_vlm_analysis,
    make_section_layout,
)


def _build_test_vehicle():
    vehicle = RCAIDE.Vehicle()
    vehicle.tag = "section_morph_mission_test"
    vehicle.mass_properties.max_takeoff = 1200.0
    vehicle.mass_properties.takeoff = 1200.0
    vehicle.mass_properties.operating_empty = 1200.0
    vehicle.mass_properties.payload = 0.0
    vehicle.mass_properties.fuel = 0.0
    vehicle.mass_properties.max_payload = 0.0
    vehicle.mass_properties.max_fuel = 0.0
    vehicle.mass_properties.max_zero_fuel = 1200.0
    vehicle.mass_properties.center_of_gravity = [[1.0, 0.0, 0.0]]
    vehicle.mass_properties.moments_of_inertia.tensor = np.diag([1000.0, 2000.0, 3000.0])

    wing = RCAIDE.Library.Components.Wings.Main_Wing()
    wing.tag = "main_wing"
    wing.origin = [[0.0, 0.0, 0.0]]
    wing.spans.projected = 16.0
    wing.chords.root = 3.0
    wing.areas.reference = 36.0
    wing.aspect_ratio = 16.0**2 / 36.0
    wing.taper = 0.5
    wing.sweeps.quarter_chord = 0.0
    wing.dihedral = 0.0
    wing.thickness_to_chord = 0.12
    wing.vertical = False
    wing.xz_plane_symmetric = True
    wing.yz_plane_symmetric = False
    wing.xy_plane_symmetric = False
    wing.twists.root = np.deg2rad(2.0)
    wing.twists.tip = np.deg2rad(-1.0)

    root = RCAIDE.Library.Components.Wings.Segments.Segment()
    root.tag = "root"
    root.percent_span_location = 0.0
    root.root_chord_percent = 1.0
    root.twist = wing.twists.root
    root.dihedral_outboard = 0.0
    root.sweeps.quarter_chord = 0.0
    root.thickness_to_chord = 0.12

    tip = RCAIDE.Library.Components.Wings.Segments.Segment()
    tip.tag = "tip"
    tip.percent_span_location = 1.0
    tip.root_chord_percent = 0.5
    tip.twist = wing.twists.tip
    tip.dihedral_outboard = 0.0
    tip.sweeps.quarter_chord = 0.0
    tip.thickness_to_chord = 0.12

    wing.segments.append(root)
    wing.segments.append(tip)
    vehicle.append_component(wing)

    # RCAIDE's mission pre-processor records network topology even for a
    # kinematic aircraft with no installed propulsors.
    empty_network = RCAIDE.Framework.Networks.Network()
    empty_network.tag = "empty_network"
    vehicle.networks.append(empty_network)
    return vehicle


def _build_test_analyses(vehicle):
    analyses = RCAIDE.Framework.Analyses.Vehicle()
    analyses.vehicle = vehicle

    geometry = RCAIDE.Framework.Analyses.Geometry.Geometry()
    geometry.settings.overwrite_reference = True
    analyses.append(geometry)

    weights = RCAIDE.Framework.Analyses.Weights.Weights()
    weights.settings.run_weights_analysis = False
    weights.settings.run_center_of_gravity_analysis = False
    weights.settings.run_moments_of_inertia_analysis = False
    weights.settings.update_fuel_mass = False
    weights.print_weight_analysis_report = False
    analyses.append(weights)

    aerodynamics = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method()
    aerodynamics.settings.use_surrogate = False
    aerodynamics.settings.train_surrogates = False
    aerodynamics.settings.model_fuselage = False
    aerodynamics.settings.number_of_spanwise_vortices = 4
    aerodynamics.settings.number_of_chordwise_vortices = 3
    aerodynamics.settings.spanwise_cosine_spacing = False
    aerodynamics.settings.use_VORLAX_matrix_calculation = False
    aerodynamics.settings.leading_edge_suction_multiplier = 1.0
    aerodynamics.settings.horizontal_tail_dynamic_pressure_ratio = 1.0
    analyses.append(aerodynamics)

    energy = RCAIDE.Framework.Analyses.Energy.Energy()
    energy.verbose = False
    analyses.append(energy)

    analyses.append(RCAIDE.Framework.Analyses.Planets.Earth())
    analyses.append(RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976())
    return analyses


def _make_morphed_layout():
    eta = np.linspace(0.0, 1.0, 5)  # four spanwise panels per side
    xi = np.linspace(0.0, 1.0, 4)   # three chordwise panels
    camber = np.tile(0.018 * np.sin(np.pi * xi), (eta.size, 1))
    return make_section_layout(
        span=8.6,
        root_chord=3.1,
        origin=[0.08, 0.0, 0.04],
        eta=eta,
        xi=xi,
        chord_ratio=np.array([1.0, 0.86, 0.72, 0.59, 0.48]),
        leading_edge_x=np.array([0.0, 0.012, 0.027, 0.045, 0.065]),
        leading_edge_z=np.array([0.0, 0.001, 0.003, 0.006, 0.01]),
        twist=np.deg2rad(np.array([2.0, 1.2, 0.2, -0.4, -1.0])),
        camber=camber,
    )


def _build_two_phase_mission(analyses):
    mission = RCAIDE.Framework.Mission.Sequential_Segments()
    mission.tag = "section_morph_two_phase_mission"
    segments = RCAIDE.Framework.Mission.Segments

    base = segments.Segment()
    base.state.numerics.number_of_control_points = 3
    base.state.numerics.mission_solver.type = "root_finder"

    climb = segments.Climb.Constant_Speed_Constant_Rate(base)
    climb.tag = "climb"
    climb.analyses.extend(analyses)
    climb.altitude_start = 0.0
    climb.altitude_end = 800.0
    climb.air_speed = 55.0
    climb.climb_rate = 4.0
    climb.flight_dynamics.force_z = True
    climb.assigned_control_variables.pitch_angle.active = True
    climb.assigned_control_variables.pitch_angle.initial_guess_values = [[np.deg2rad(4.0)]]
    mission.append_segment(climb)

    cruise = segments.Cruise.Constant_Speed_Constant_Altitude(base)
    cruise.tag = "cruise"
    cruise.analyses.extend(analyses)
    cruise.altitude = 800.0
    cruise.air_speed = 55.0
    cruise.distance = 2500.0
    cruise.flight_dynamics.force_z = True
    cruise.assigned_control_variables.pitch_angle.active = True
    cruise.assigned_control_variables.pitch_angle.initial_guess_values = [[np.deg2rad(4.0)]]
    mission.append_segment(cruise)
    return mission


def test_section_morph_runs_through_real_sequential_segments_and_vlm(monkeypatch):
    vehicle = _build_test_vehicle()
    analyses = _build_test_analyses(vehicle)
    mission = _build_two_phase_mission(analyses)

    # The mission owns the actual analysis instance used by its first segment.
    first_segment = mission.segments["climb"]
    aero_analysis = first_segment.analyses.aerodynamics
    layout = _make_morphed_layout()
    attach_section_layouts_to_vlm_analysis(
        aero_analysis, {"main_wing": layout}
    )

    # Count calls at the original upstream VLM boundary. The section-morph
    # dispatcher must pass an injected, case-broadcast vortex distribution.
    adapter_module = importlib.import_module("cross_layout_morphing.rcaide_mission")
    evaluate_module = importlib.import_module(
        "RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.evaluate_VLM"
    )
    adapter_module._install_vlm_dispatcher()
    original_vlm = evaluate_module._section_morph_original_vlm
    received_distributions = []

    def counted_vlm(conditions, settings, geometry, VD=None):
        assert VD is not None, "the mission VLM call bypassed section-lattice injection"
        received_distributions.append(VD)
        return original_vlm(conditions, settings, geometry, VD=VD)

    monkeypatch.setattr(evaluate_module, "_section_morph_original_vlm", counted_vlm)

    result = mission.evaluate()
    assert result is mission
    assert len(mission.segments) == 2
    assert aero_analysis.vortex_distribution is not None
    assert len(received_distributions) >= 4

    base_x = np.asarray(aero_analysis.vortex_distribution.XA1)[0]
    first_injected_x = np.asarray(received_distributions[0].XA1)[0]
    assert not np.allclose(first_injected_x, base_x)

    for tag, segment in mission.segments.items():
        conditions = segment.state.conditions
        lift = np.asarray(conditions.aerodynamics.coefficients.lift.inviscid.total)
        induced_drag = np.asarray(
            conditions.aerodynamics.coefficients.drag.induced.inviscid
        )
        assert lift.shape[0] == 3
        assert induced_drag.shape[0] == 3
        assert np.isfinite(lift).all(), f"{tag}: non-finite lift in mission results"
        assert np.isfinite(induced_drag).all(), f"{tag}: non-finite induced drag"
        assert np.all(lift > 0.0), f"{tag}: expected positive lift"
        assert np.all(induced_drag >= 0.0), f"{tag}: expected non-negative induced drag"
        assert segment.state.numerics.mission_solver.converged is True


def _build_test_turbofan(fuel):
    """Build and size a small real RCAIDE turbofan for the powered Mission test."""
    from RCAIDE.Library.Methods.Powertrain.Propulsors.Turbofan import design_turbofan

    turbofan = RCAIDE.Library.Components.Powertrain.Propulsors.Turbofan()
    turbofan.tag = "test_turbofan"
    turbofan.origin = [[0.0, 0.0, 0.0]]
    turbofan.length = 1.6
    turbofan.diameter = 1.0
    turbofan.bypass_ratio = 2.0
    turbofan.design_altitude = 400.0
    turbofan.design_mach_number = 0.16
    turbofan.design_thrust = 3000.0
    turbofan.working_fluid = RCAIDE.Library.Attributes.Gases.Air()

    ram = RCAIDE.Library.Components.Powertrain.Converters.Ram()
    ram.tag = "test_ram"
    turbofan.ram = ram

    inlet_nozzle = RCAIDE.Library.Components.Powertrain.Converters.Compression_Nozzle()
    inlet_nozzle.tag = "test_inlet_nozzle"
    inlet_nozzle.polytropic_efficiency = 0.98
    inlet_nozzle.pressure_ratio = 1.0
    turbofan.inlet_nozzle = inlet_nozzle

    fan = RCAIDE.Library.Components.Powertrain.Converters.Fan()
    fan.tag = "test_fan"
    fan.polytropic_efficiency = 0.93
    fan.pressure_ratio = 1.7
    turbofan.fan = fan

    low_pressure_compressor = RCAIDE.Library.Components.Powertrain.Converters.Compressor()
    low_pressure_compressor.tag = "test_lpc"
    low_pressure_compressor.polytropic_efficiency = 0.91
    low_pressure_compressor.pressure_ratio = 1.9
    turbofan.low_pressure_compressor = low_pressure_compressor

    high_pressure_compressor = RCAIDE.Library.Components.Powertrain.Converters.Compressor()
    high_pressure_compressor.tag = "test_hpc"
    high_pressure_compressor.polytropic_efficiency = 0.91
    high_pressure_compressor.pressure_ratio = 10.0
    turbofan.high_pressure_compressor = high_pressure_compressor

    combustor = RCAIDE.Library.Components.Powertrain.Converters.Combustor()
    combustor.tag = "test_combustor"
    combustor.efficiency = 0.99
    combustor.alphac = 1.0
    combustor.turbine_inlet_temperature = 1550.0
    combustor.pressure_ratio = 0.95
    combustor.fuel_data = fuel
    turbofan.combustor = combustor

    high_pressure_turbine = RCAIDE.Library.Components.Powertrain.Converters.Turbine()
    high_pressure_turbine.tag = "test_hpt"
    high_pressure_turbine.mechanical_efficiency = 0.99
    high_pressure_turbine.polytropic_efficiency = 0.93
    turbofan.high_pressure_turbine = high_pressure_turbine

    low_pressure_turbine = RCAIDE.Library.Components.Powertrain.Converters.Turbine()
    low_pressure_turbine.tag = "test_lpt"
    low_pressure_turbine.mechanical_efficiency = 0.99
    low_pressure_turbine.polytropic_efficiency = 0.93
    turbofan.low_pressure_turbine = low_pressure_turbine

    core_nozzle = RCAIDE.Library.Components.Powertrain.Converters.Expansion_Nozzle()
    core_nozzle.tag = "test_core_nozzle"
    core_nozzle.polytropic_efficiency = 0.95
    core_nozzle.pressure_ratio = 0.99
    core_nozzle.diameter = 0.92
    turbofan.core_nozzle = core_nozzle

    fan_nozzle = RCAIDE.Library.Components.Powertrain.Converters.Expansion_Nozzle()
    fan_nozzle.tag = "test_fan_nozzle"
    fan_nozzle.polytropic_efficiency = 0.95
    fan_nozzle.pressure_ratio = 0.99
    fan_nozzle.diameter = 1.659
    turbofan.fan_nozzle = fan_nozzle

    # Use RCAIDE's thermodynamic cycle sizing and off-design matching; this is
    # intentionally not a prescribed-thrust stub or a mocked propulsor.
    design_turbofan(turbofan)
    return turbofan


def _attach_test_fuel_network(vehicle):
    """Attach a real Jet-A fuel tank, fuel line and turbofan to the test vehicle."""
    fuel = RCAIDE.Library.Attributes.Propellants.Jet_A()
    fuel_line = RCAIDE.Library.Components.Powertrain.Distributors.Fuel_Line()
    fuel_line.tag = "test_fuel_line"
    fuel_line.length = 2.0
    fuel_line.working_fluid = fuel
    fuel_line.pipe.diameters.internal = 0.02

    fuel_tank = RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Non_Integral_Tank()
    fuel_tank.tag = "test_fuel_tank"
    fuel_tank.geometry_type = "prismatic"
    fuel_tank.lengths.external = 1.0
    fuel_tank.widths.external = 0.5
    fuel_tank.heights.external = 0.5
    fuel_tank.origin = [[0.0, 0.0, 0.0]]
    fuel_tank.fuel = fuel
    fuel_tank.fuel.mass_properties.mass = 100.0
    fuel_tank.assigned_distributors = [[fuel_line.tag]]
    fuel_tank.compute_volume(vehicle.wings, vehicle.fuselages, [fuel_tank])

    turbofan = _build_test_turbofan(fuel)
    turbofan.assigned_distributors = [[fuel_line.tag]]

    network = RCAIDE.Framework.Networks.Fuel()
    network.tag = "test_fuel_network"
    network.propulsors.append(turbofan)
    network.sources.append(fuel_tank)
    network.distributors.append(fuel_line)
    vehicle.networks.append(network)
    return turbofan, fuel_tank


def _build_powered_two_phase_mission(analyses, propulsor_tag, jacobian="finite_difference"):
    """Build climb/cruise with throttle and both longitudinal/vertical force balance."""
    mission = RCAIDE.Framework.Mission.Sequential_Segments()
    mission.tag = "section_morph_powered_two_phase_mission"
    segments = RCAIDE.Framework.Mission.Segments

    base = segments.Segment()
    base.state.numerics.number_of_control_points = 3
    base.state.numerics.mission_solver.type = "root_finder"
    base.state.numerics.mission_solver.jacobian = jacobian

    climb = segments.Climb.Constant_Speed_Constant_Rate(base)
    climb.tag = "powered_climb"
    climb.analyses.extend(analyses)
    climb.altitude_start = 0.0
    climb.altitude_end = 800.0
    climb.air_speed = 55.0
    climb.climb_rate = 4.0
    mission.append_segment(climb)

    cruise = segments.Cruise.Constant_Speed_Constant_Altitude(base)
    cruise.tag = "powered_cruise"
    cruise.analyses.extend(analyses)
    cruise.altitude = 800.0
    cruise.air_speed = 55.0
    cruise.distance = 2500.0
    mission.append_segment(cruise)

    for segment in mission.segments:
        segment.state.numerics.mission_solver.jacobian = jacobian
        segment.flight_dynamics.force_x = True
        segment.flight_dynamics.force_z = True
        segment.assigned_control_variables.throttle.active = True
        segment.assigned_control_variables.throttle.assigned_propulsors = [[propulsor_tag]]
        segment.assigned_control_variables.throttle.initial_guess_values = [[0.65]]
        segment.assigned_control_variables.pitch_angle.active = True
        segment.assigned_control_variables.pitch_angle.initial_guess_values = [[np.deg2rad(4.0)]]

    return mission


def test_section_morph_runs_through_powered_mission_and_consumes_fuel(monkeypatch):
    vehicle = _build_test_vehicle()
    vehicle.mass_properties.operating_empty = 1100.0
    vehicle.mass_properties.fuel = 100.0
    vehicle.mass_properties.max_fuel = 100.0
    vehicle.mass_properties.max_zero_fuel = 1100.0
    turbofan, fuel_tank = _attach_test_fuel_network(vehicle)
    analyses = _build_test_analyses(vehicle)
    mission = _build_powered_two_phase_mission(analyses, turbofan.tag)

    aero_analysis = mission.segments["powered_climb"].analyses.aerodynamics
    attach_section_layouts_to_vlm_analysis(
        aero_analysis, {"main_wing": _make_morphed_layout()}
    )

    # Instrument the dispatcher's upstream VLM target, not evaluate_VLM.VLM:
    # replacing the latter would bypass the ContextVar dispatcher itself.
    adapter_module = importlib.import_module("cross_layout_morphing.rcaide_mission")
    evaluate_module = importlib.import_module(
        "RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.evaluate_VLM"
    )
    adapter_module._install_vlm_dispatcher()
    original_vlm = evaluate_module._section_morph_original_vlm
    received_distributions = []

    def counted_vlm(conditions, settings, geometry, VD=None):
        assert VD is not None, "powered Mission VLM call bypassed section-lattice injection"
        received_distributions.append(VD)
        return original_vlm(conditions, settings, geometry, VD=VD)

    # _install_vlm_dispatcher refreshes its module-global target from this
    # attribute each time the analysis runs, so instrument the stable source.
    monkeypatch.setattr(evaluate_module, "_section_morph_original_vlm", counted_vlm)

    result = mission.evaluate()
    assert result is mission
    assert len(mission.segments) == 2
    assert len(received_distributions) >= 4

    initial_fuel_mass = float(fuel_tank.fuel.mass_properties.mass)
    segment_fuel_masses = []
    for tag, segment in mission.segments.items():
        conditions = segment.state.conditions
        solver = segment.state.numerics.mission_solver
        assert solver.converged is True, f"{tag}: powered Mission did not converge"

        propulsor_conditions = conditions.energy.propulsors[turbofan.tag]
        thrust = np.asarray(propulsor_conditions.thrust)
        fuel_flow = np.asarray(propulsor_conditions.fuel_mass_flow_rate)
        tank_conditions = conditions.energy.sources[fuel_tank.tag]
        fuel_mass = np.asarray(tank_conditions.fuel_mass).reshape(-1)

        assert np.isfinite(thrust).all(), f"{tag}: non-finite turbofan thrust"
        assert np.all(thrust[:, 0] > 0.0), f"{tag}: expected positive turbofan thrust"
        assert np.isfinite(fuel_flow).all(), f"{tag}: non-finite turbofan fuel flow"
        assert np.all(fuel_flow > 0.0), f"{tag}: expected positive fuel consumption"
        assert np.isfinite(fuel_mass).all(), f"{tag}: non-finite tank fuel mass"
        assert np.all(np.diff(fuel_mass) <= 1e-8), f"{tag}: tank fuel mass must not increase"
        assert np.all(fuel_mass >= 0.0), f"{tag}: tank fuel mass became negative"
        assert np.max(np.abs(segment.state.residuals.mission.force_x)) < 1e-4
        assert np.max(np.abs(segment.state.residuals.mission.force_z)) < 1e-4
        segment_fuel_masses.append(fuel_mass)

    assert segment_fuel_masses[0][0] == pytest.approx(initial_fuel_mass)
    assert segment_fuel_masses[-1][-1] < initial_fuel_mass
    assert segment_fuel_masses[-1][-1] < segment_fuel_masses[0][-1]


def test_powered_mission_compiled_jacobian_matches_finite_difference(monkeypatch):
    """The compiled RCAIDE/JAX root Jacobian must solve the same powered mission."""
    def build_case(jacobian):
        vehicle = _build_test_vehicle()
        vehicle.mass_properties.operating_empty = 1100.0
        vehicle.mass_properties.fuel = 100.0
        vehicle.mass_properties.max_fuel = 100.0
        vehicle.mass_properties.max_zero_fuel = 1100.0
        turbofan, fuel_tank = _attach_test_fuel_network(vehicle)
        analyses = _build_test_analyses(vehicle)
        mission = _build_powered_two_phase_mission(
            analyses, turbofan.tag, jacobian=jacobian
        )
        aero_analysis = mission.segments["powered_climb"].analyses.aerodynamics
        attach_section_layouts_to_vlm_analysis(
            aero_analysis, {"main_wing": _make_morphed_layout()}
        )
        return mission, turbofan, fuel_tank

    finite_difference, fd_engine, fd_tank = build_case("finite_difference")
    finite_difference.evaluate()

    import jax
    jax.config.update("jax_enable_x64", True)

    solver_module = importlib.import_module("RCAIDE.Library.Mission.Solver.solver")
    original_compiled_jacobian = solver_module.compiled_root_finder_jacobian
    compiled_calls = []

    def counted_compiled_jacobian(unknowns, segment, layout, unknown_scale, residual_scale):
        compiled_calls.append(segment.tag)
        return original_compiled_jacobian(
            unknowns, segment, layout, unknown_scale, residual_scale
        )

    monkeypatch.setattr(
        solver_module, "compiled_root_finder_jacobian", counted_compiled_jacobian
    )
    compiled, jax_engine, jax_tank = build_case("compiled")
    compiled.evaluate()

    assert set(compiled_calls) == {"powered_climb", "powered_cruise"}
    for tag in ("powered_climb", "powered_cruise"):
        fd_segment = finite_difference.segments[tag]
        jax_segment = compiled.segments[tag]
        assert jax_segment.state.numerics.mission_solver.jacobian == "compiled"
        assert jax_segment.state.numerics.mission_solver.converged is True
        np.testing.assert_allclose(
            jax_segment.state.unknowns.pack_array(),
            fd_segment.state.unknowns.pack_array(),
            rtol=2e-4,
            atol=2e-6,
        )

    fd_final_fuel = float(
        finite_difference.segments["powered_cruise"].state.conditions.energy.sources[
            fd_tank.tag
        ].fuel_mass[-1, 0]
    )
    jax_final_fuel = float(
        compiled.segments["powered_cruise"].state.conditions.energy.sources[
            jax_tank.tag
        ].fuel_mass[-1, 0]
    )
    assert jax_final_fuel < float(jax_tank.fuel.mass_properties.mass)
    assert jax_final_fuel == pytest.approx(fd_final_fuel, rel=2e-4, abs=2e-5)
    assert jax_engine.tag == fd_engine.tag

    # Section geometry is a real compiled Mission input, not a closure-only
    # constant. Verify its residual derivative through VLM and the powered
    # force-balance equations against a central finite difference.
    compiled_residual = importlib.import_module(
        "RCAIDE.Library.Mission.Solver.compiled_residual"
    )
    cruise_segment = compiled.segments["powered_cruise"]
    compiled_segment, inputs = compiled_residual.compile_segment(cruise_segment)
    twist_path_index = next(
        index for index, path in enumerate(compiled_segment.paths)
        if "section_morph_layouts" in path and path.endswith(".twist")
    )
    x = compiled_residual.unknowns_vector(cruise_segment.state.unknowns)
    direction = [np.zeros_like(np.asarray(value)) for value in inputs]
    direction[twist_path_index][-1] = 1.0
    automatic = np.asarray(
        compiled_segment.input_derivative(x, inputs, tuple(direction))
    )

    step = 1.0e-4
    inputs_plus = [np.array(value, copy=True) for value in inputs]
    inputs_minus = [np.array(value, copy=True) for value in inputs]
    inputs_plus[twist_path_index][-1] += step
    inputs_minus[twist_path_index][-1] -= step
    residual_plus = compiled_residual.residual_of_inputs(
        cruise_segment, x, compiled_segment.paths, inputs_plus
    )
    residual_minus = compiled_residual.residual_of_inputs(
        cruise_segment, x, compiled_segment.paths, inputs_minus
    )
    finite_difference_gradient = (residual_plus - residual_minus) / (2.0 * step)
    assert np.isfinite(automatic).all()
    assert np.linalg.norm(automatic) > 1e-8
    np.testing.assert_allclose(
        automatic, finite_difference_gradient, rtol=5e-3, atol=2e-6
    )
