"""Integration checks against the pinned upstream RCAIDE VLM solver."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import sys
import types
import numpy as np
import pytest
from cross_layout_morphing import blend_layouts, make_section_layout, section_lattice_fields, section_mesh_fields, section_reference_values

class _Data(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc
    def __setattr__(self, name, value):
        self[name] = value

class _WingContainer(dict):
    def __iter__(self):
        return iter(self.values())

def _load_pinned_vlm(monkeypatch):
    root = Path(__file__).parents[1] / "upstream" / "RCAIDE_LEADS" / "RCAIDE"
    vlm_dir = root / "Library" / "Methods" / "Aerodynamics" / "Vortex_Lattice_Method"
    if not (vlm_dir / "VLM.py").is_file():
        pytest.skip("pinned RCAIDE submodule is not checked out")
    def package(name, path=None):
        item = types.ModuleType(name)
        item.__path__ = [] if path is None else [str(path)]
        monkeypatch.setitem(sys.modules, name, item)
        return item
    rcaide = package("RCAIDE", root)
    framework = package("RCAIDE.Framework", root / "Framework")
    library = package("RCAIDE.Library", root / "Library")
    methods = package("RCAIDE.Library.Methods", root / "Library" / "Methods")
    aero = package("RCAIDE.Library.Methods.Aerodynamics", root / "Library" / "Methods" / "Aerodynamics")
    vlm_package = package("RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method", vlm_dir)
    framework_core = package("RCAIDE.Framework.Core")
    def array_namespace(*values):
        for value in values:
            if hasattr(value, "aval") or type(value).__module__.startswith(("jax", "jaxlib")):
                import jax.numpy as jnp
                return jnp
        return np
    framework_core.Data = _Data
    framework_core.array_namespace = array_namespace
    framework.Core = framework_core
    rcaide.Framework = framework
    rcaide.Library = library
    library.Methods = methods
    methods.Aerodynamics = aero
    aero.Vortex_Lattice_Method = vlm_package
    components = package("RCAIDE.Library.Components")
    components.Wings = types.SimpleNamespace(
        Main_Wing=type("Main_Wing", (), {}),
        Blended_Wing_Body=type("Blended_Wing_Body", (), {}),
        Horizontal_Tail=type("Horizontal_Tail", (), {}),
    )
    library.Components = components

    geometry_methods = package("RCAIDE.Library.Methods.Geometry")
    airfoil_module = package("RCAIDE.Library.Methods.Geometry.Airfoil")
    airfoil_module.compute_naca_4series = lambda *args, **kwargs: None
    airfoil_module.import_airfoil_geometry = lambda *args, **kwargs: None
    planform_module = package("RCAIDE.Library.Methods.Geometry.Planform")
    convert_sweep_module = package("RCAIDE.Library.Methods.Geometry.Planform.convert_sweep")
    convert_sweep_module.convert_sweep_segments = lambda *args, **kwargs: None
    methods.Geometry = geometry_methods
    geometry_methods.Airfoil = airfoil_module
    geometry_methods.Planform = planform_module
    planform_module.convert_sweep = convert_sweep_module
    extract_module = package("RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.extract_wing_collocation_points")
    extract_module.extract_wing_collocation_points = lambda *args, **kwargs: None
    for name in ("RCAIDE.Library.Methods.Powertrain", "RCAIDE.Library.Methods.Powertrain.Converters", "RCAIDE.Library.Methods.Powertrain.Converters.Rotor"):
        package(name)
    rotor_module = package("RCAIDE.Library.Methods.Powertrain.Converters.Rotor.compute_rotor_wake_induced_velocity")
    rotor_module.compute_rotor_wake_induced_velocity = lambda *args, **kwargs: None
    def load_source(module_name, filename):
        spec = importlib.util.spec_from_file_location(module_name, vlm_dir / filename)
        loaded = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, module_name, loaded)
        spec.loader.exec_module(loaded)
        return loaded
    prefix = "RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method"
    postprocess = load_source(prefix + ".postprocess_vortex_distribution", "postprocess_vortex_distribution.py")
    load_source(prefix + ".compute_wing_induced_velocity", "compute_wing_induced_velocity.py")
    load_source(prefix + ".compute_RHS_matrix", "compute_RHS_matrix.py")
    generator = package(prefix + ".generate_vortex_distribution")
    def assemble(one_case, n_cases):
        assembled = _Data()
        for key, value in one_case.items():
            xp = array_namespace(value)
            value = xp.asarray(value)
            value = value[None, :, :] if key == "normals" else xp.atleast_2d(value)
            if n_cases > 1:
                value = xp.tile(value, (n_cases,) + (1,) * (value.ndim - 1))
            assembled[key] = value
        return assembled
    generator.assemble_vortex_distribution = assemble
    def repeat_vortex_distribution(vd, n_cases):
        repeated = _Data()
        for key, value in vd.items():
            value = value[:1]
            xp = array_namespace(value)
            repeated[key] = xp.tile(value, (n_cases,) + (1,) * (value.ndim - 1)) if n_cases > 1 else value
        return repeated
    generator.repeat_vortex_distribution = repeat_vortex_distribution
    generator.generate_vortex_distribution = lambda *args, **kwargs: None
    wing_generator = load_source(prefix + ".generate_wing_vortex_distribution", "generate_wing_vortex_distribution.py")
    vlm = load_source(prefix + ".VLM", "VLM.py")
    return _Data, postprocess, generator, wing_generator, vlm

def _make_layout(scale=1.0, camber_scale=1.0, x_offset=1.0, z_offset=0.5):
    eta = np.array([0.0, 0.5, 1.0])
    xi = np.linspace(0.0, 1.0, 5)
    camber = np.tile(0.04 * np.sin(np.pi * xi), (eta.size, 1)) * camber_scale
    return make_section_layout(
        span=8.0 * scale, root_chord=3.0 * scale, origin=[x_offset, 0.0, z_offset],
        eta=eta, xi=xi, chord_ratio=np.array([1.0, 0.75, 0.5]),
        leading_edge_x=np.array([0.0, 0.04, 0.1]), leading_edge_z=np.array([0.0, 0.01, 0.03]),
        twist=np.deg2rad(np.array([2.0, 0.0, -1.0])), camber=camber,
    )

def _base_vortex_distribution(layout, settings, Data, postprocess, assemble, wing_generator):
    """Generate the reference lattice with the pinned upstream wing mesher."""
    n_sw, n_cw = layout.eta.size - 1, layout.xi.size - 1
    reference = section_reference_values(layout, symmetric=True)

    segments = _WingContainer()
    for i, eta_i in enumerate(layout.eta):
        segment = Data()
        segment.root_chord_percent = float(layout.chord_ratio[i])
        segment.twist = float(layout.twist[i])
        segment.percent_span_location = float(eta_i)
        segment.origin = [[
            float(layout.span * layout.leading_edge_x[i]),
            0.0,
            float(layout.span * layout.leading_edge_z[i]),
        ]]
        if i < n_sw:
            delta_eta = float(layout.eta[i + 1] - eta_i)
            segment.sweeps = Data(leading_edge=float(np.arctan(
                (layout.leading_edge_x[i + 1] - layout.leading_edge_x[i]) / delta_eta
            )))
            segment.dihedral_outboard = float(np.arctan(
                (layout.leading_edge_z[i + 1] - layout.leading_edge_z[i]) / delta_eta
            ))
        else:
            segment.sweeps = Data(leading_edge=0.0)
            segment.dihedral_outboard = 0.0
        segments[f"section_{i}"] = segment

    wing = Data()
    wing.tag = "main_wing"
    wing.spans = Data(projected=2.0 * layout.span)
    wing.chords = Data(root=layout.root_chord)
    wing.areas = Data(projected=reference["reference_area"])
    wing.origin = np.asarray(layout.origin, dtype=float).reshape(1, 3)
    wing.xz_plane_symmetric = True
    wing.yz_plane_symmetric = False
    wing.xy_plane_symmetric = False
    wing.vertical = False
    wing.vortex_lift = False
    wing.segments = segments
    wing.control_surfaces = _WingContainer()

    bounds = np.concatenate((
        layout.eta[:1],
        0.5 * (layout.eta[:-1] + layout.eta[1:]),
        layout.eta[-1:],
    ))
    station_layout = Data()
    station_layout.stations = []
    for i in range(n_sw + 1):
        station = Data()
        station.segment = max(0, min(i - 1, n_sw - 1))
        station.airfoil_x = np.asarray(layout.xi, dtype=float)
        station.airfoil_z = np.asarray(layout.camber[i], dtype=float)
        station.span_fraction_start = bounds[i]
        station.span_fraction_end = bounds[i + 1]
        station.control_surfaces = []
        station.starts_strip = i < n_sw
        station_layout.stations.append(station)

    case_fields = [
        "XAH", "YAH", "ZAH", "XBH", "YBH", "ZBH", "XCH", "YCH", "ZCH",
        "XA1", "YA1", "ZA1", "XA2", "YA2", "ZA2",
        "XB1", "YB1", "ZB1", "XB2", "YB2", "ZB2",
        "XAC", "YAC", "ZAC", "XBC", "YBC", "ZBC", "XC", "YC", "ZC",
        "X", "Y", "Z", "CS", "DY", "surface_ID", "surface_ID_full",
        "panels_per_strip", "chordwise_panel_number", "leading_edge_indices",
        "trailing_edge_indices", "exposed_leading_edge_flag",
    ]
    one = Data()
    for field in case_fields:
        one[field] = []
    for field in ("XC_TE", "YC_TE", "ZC_TE", "XA_TE", "YA_TE", "ZA_TE",
                  "XB_TE", "YB_TE", "ZB_TE", "Y_SW"):
        one[field] = np.empty((0, 1))
    one.n_w = 0
    one.n_f = 0
    one.n_cp = 0
    one.n_sw = np.array([], dtype=np.int16)
    one.n_cw = np.array([], dtype=np.int16)
    one.chordwise_breaks = np.array([], dtype=np.int32)
    one.spanwise_breaks = np.array([], dtype=np.int32)
    one.symmetric_wings = np.array([], dtype=np.int32)
    one.vertical_wing = np.array([], dtype=np.int32)
    one.horizontal_tail = np.array([], dtype=np.int32)
    one.leading_edge_sweeps = np.array([], dtype=bool)
    one.chord_lengths = np.array([])
    one.tangent_incidence_angle = np.array([])
    one.chord_widths = np.array([])
    one.wing_areas = []
    one.vortex_lift = []
    one.counter = 0

    one = wing_generator.generate_wing_vortex_distribution(
        one, wing, n_cw, n_sw, False, station_layout
    )
    for field in case_fields:
        one[field] = np.concatenate(one[field])
    one.wing_areas = np.stack(one.wing_areas)
    one = postprocess.postprocess_vortex_distribution(one, settings)
    return assemble.assemble_vortex_distribution(one, 1)

def _make_geometry(layout, Data):
    reference = section_reference_values(layout, symmetric=True)
    wing = Data()
    wing.tag, wing.xz_plane_symmetric = "main_wing", True
    wing.vertical, wing.yz_plane_symmetric, wing.xy_plane_symmetric = False, False, False
    wing.areas = Data(reference=reference["reference_area"])
    geometry = Data()
    geometry.wings = _WingContainer(main_wing=wing)
    geometry.networks = []
    geometry.mass_properties = Data(center_of_gravity=[[0.25, 0.0, 0.5]])
    geometry.reference_area = reference["reference_area"]
    geometry.reference_span = reference["reference_span"]
    geometry.reference_chord = reference["reference_chord"]
    return geometry

def _conditions(Data):
    conditions = Data()
    conditions.aerodynamics = Data()
    conditions.aerodynamics.angles = Data(alpha=np.array([[np.deg2rad(4.0)]]), beta=np.array([[0.0]]))
    conditions.freestream = Data(mach_number=np.array([[0.15]]), velocity=np.array([[50.0]]))
    conditions.static_stability = Data(pitch_rate=np.array([[0.0]]), roll_rate=np.array([[0.0]]), yaw_rate=np.array([[0.0]]))
    return conditions

def _solve(vlm, conditions, settings, geometry, vd, layout):
    reference = section_reference_values(layout, symmetric=True)
    geometry.reference_area, geometry.reference_span, geometry.reference_chord = (
        reference["reference_area"], reference["reference_span"], reference["reference_chord"]
    )
    geometry.wings["main_wing"].areas.reference = reference["reference_area"]
    return vlm.VLM(conditions, settings, geometry, VD=vd)

def _replace_lattice_fields(base, field_names, values, Data):
    updated = Data()
    for key, value in base.items():
        updated[key] = value
    for key, value in zip(field_names, values):
        updated[key] = value
    return updated

def test_morph_endpoints_match_full_pinned_vlm_solution(monkeypatch):
    """The real upstream VLM gives the same solution at both exact morph endpoints."""
    pytest.importorskip("scipy")
    Data, postprocess, generator, wing_generator, vlm = _load_pinned_vlm(monkeypatch)
    a = _make_layout()
    b = _make_layout(scale=1.15, camber_scale=0.45, x_offset=1.2, z_offset=0.6)
    settings = Data(
        leading_edge_suction_multiplier=1.0, use_surrogate=False,
        use_VORLAX_matrix_calculation=False, horizontal_tail_dynamic_pressure_ratio=1.0,
    )
    geometry = _make_geometry(a, Data)
    conditions = _conditions(Data)
    base_a = _base_vortex_distribution(a, settings, Data, postprocess, generator, wing_generator)
    direct_b = _base_vortex_distribution(b, settings, Data, postprocess, generator, wing_generator)
    fields0 = section_lattice_fields(base_a, geometry, {"main_wing": blend_layouts(a, b, 0.0)}, settings)
    fields1 = section_lattice_fields(base_a, geometry, {"main_wing": blend_layouts(a, b, 1.0)}, settings)
    for name, value in zip(vlm.LATTICE_FIELDS, fields0):
        np.testing.assert_allclose(value, base_a[name], rtol=1e-11, atol=1e-11)
    for name, value in zip(vlm.LATTICE_FIELDS, fields1):
        np.testing.assert_allclose(value, direct_b[name], rtol=1e-11, atol=1e-11)
    injected_a = _replace_lattice_fields(base_a, vlm.LATTICE_FIELDS, fields0, Data)
    injected_b = _replace_lattice_fields(base_a, vlm.LATTICE_FIELDS, fields1, Data)
    direct_a_result = _solve(vlm, conditions, settings, geometry, base_a, a)
    injected_a_result = _solve(vlm, conditions, settings, geometry, injected_a, a)
    direct_b_result = _solve(vlm, conditions, settings, geometry, direct_b, b)
    injected_b_result = _solve(vlm, conditions, settings, geometry, injected_b, b)
    for key in ("CLift", "CDrag_induced", "CM", "CP", "gamma"):
        np.testing.assert_allclose(injected_a_result[key], direct_a_result[key], rtol=2e-10, atol=2e-11)
        np.testing.assert_allclose(injected_b_result[key], direct_b_result[key], rtol=2e-10, atol=2e-11)
    midpoint = blend_layouts(a, b, 0.5)
    midpoint_fields = section_lattice_fields(base_a, geometry, {"main_wing": midpoint}, settings)
    midpoint_vd = _replace_lattice_fields(base_a, vlm.LATTICE_FIELDS, midpoint_fields, Data)
    midpoint_result = _solve(vlm, conditions, settings, geometry, midpoint_vd, midpoint)
    for key in ("CLift", "CDrag_induced", "CM", "CP", "gamma"):
        assert np.isfinite(np.asarray(midpoint_result[key])).all()
    assert float(np.asarray(midpoint_result.CLift).ravel()[0]) > 0.0
    assert float(np.asarray(midpoint_result.CDrag_induced).ravel()[0]) >= 0.0



def test_full_vlm_lift_gradient_matches_finite_difference(monkeypatch):
    """Differentiate the actual upstream VLM solve through the injected lattice."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    Data, postprocess, generator, wing_generator, vlm = _load_pinned_vlm(monkeypatch)
    a = _make_layout()
    b = _make_layout(scale=1.15, camber_scale=0.45, x_offset=1.2, z_offset=0.6)
    settings = Data(
        leading_edge_suction_multiplier=1.0,
        use_surrogate=False,
        use_VORLAX_matrix_calculation=False,
        horizontal_tail_dynamic_pressure_ratio=1.0,
    )
    conditions = _conditions(Data)
    base_a = _base_vortex_distribution(a, settings, Data, postprocess, generator, wing_generator)

    def objective(fraction):
        layout = blend_layouts(a, b, fraction, xp=jnp)
        geometry = _make_geometry(layout, Data)
        fields = section_lattice_fields(
            base_a, geometry, {"main_wing": layout}, settings
        )
        vd = _replace_lattice_fields(base_a, vlm.LATTICE_FIELDS, fields, Data)
        result = vlm.VLM(conditions, settings, geometry, VD=vd)
        return result.CLift[0, 0]

    fraction, step = 0.37, 1e-4
    automatic = float(jax.jit(jax.grad(objective))(jnp.asarray(fraction)))
    finite_difference = float(
        (objective(fraction + step) - objective(fraction - step)) / (2.0 * step)
    )
    assert np.isfinite(automatic)
    np.testing.assert_allclose(automatic, finite_difference, rtol=2e-3, atol=2e-5)



def test_full_vlm_morphed_lattice_broadcasts_across_multiple_flight_cases(monkeypatch):
    """The same injected geometry supports a multi-alpha VLM solve at one Mach."""
    pytest.importorskip("scipy")
    Data, postprocess, generator, wing_generator, vlm = _load_pinned_vlm(monkeypatch)
    layout_a = _make_layout()
    layout_b = _make_layout(scale=1.1, camber_scale=0.6, x_offset=1.1, z_offset=0.55)
    layout = blend_layouts(layout_a, layout_b, 0.4)
    settings = Data(
        leading_edge_suction_multiplier=1.0,
        use_surrogate=False,
        use_VORLAX_matrix_calculation=False,
        horizontal_tail_dynamic_pressure_ratio=1.0,
    )
    geometry = _make_geometry(layout, Data)
    base_vd = _base_vortex_distribution(
        layout_a, settings, Data, postprocess, generator, wing_generator
    )
    fields = section_lattice_fields(
        base_vd, geometry, {"main_wing": layout}, settings
    )
    one_case = _replace_lattice_fields(base_vd, vlm.LATTICE_FIELDS, fields, Data)
    vd = generator.repeat_vortex_distribution(one_case, 3)

    conditions = _conditions(Data)
    conditions.aerodynamics.angles.alpha = np.deg2rad(np.array([[0.0], [4.0], [8.0]]))
    conditions.freestream.mach_number = np.full((3, 1), 0.15)
    conditions.freestream.velocity = np.full((3, 1), 50.0)
    conditions.aerodynamics.angles.beta = np.zeros((3, 1))
    conditions.static_stability.pitch_rate = np.zeros((3, 1))
    conditions.static_stability.roll_rate = np.zeros((3, 1))
    conditions.static_stability.yaw_rate = np.zeros((3, 1))

    result = vlm.VLM(conditions, settings, geometry, VD=vd)
    assert result.CLift.shape == (3, 1)
    assert result.CDrag_induced.shape == (3, 1)
    assert np.isfinite(result.CLift).all()
    assert np.isfinite(result.CDrag_induced).all()
    assert np.all(np.diff(result.CLift[:, 0]) > 0.0)



def _combine_two_symmetric_wing_vds(vd_a, vd_b, Data, postprocess, assemble):
    """Combine two one-case upstream wing lattices in RCAIDE surface order."""
    panel_fields = [
        "XA1", "YA1", "ZA1", "XA2", "YA2", "ZA2",
        "XB1", "YB1", "ZB1", "XB2", "YB2", "ZB2",
        "XAH", "YAH", "ZAH", "XBH", "YBH", "ZBH", "XCH", "YCH", "ZCH",
        "XAC", "YAC", "ZAC", "XBC", "YBC", "ZBC", "XC", "YC", "ZC",
    ]
    node_fields = ["X", "Y", "Z"]
    strip_fields = ["CS", "DY"]
    one = Data()
    for name in panel_fields + node_fields + strip_fields:
        one[name] = np.concatenate((vd_a[name][0], vd_b[name][0]))
    for name in (
        "leading_edge_indices", "trailing_edge_indices", "panels_per_strip",
        "chordwise_panel_number", "exposed_leading_edge_flag",
    ):
        one[name] = np.concatenate((vd_a[name][0], vd_b[name][0]))
    one.n_sw = np.concatenate((vd_a.n_sw[0], vd_b.n_sw[0]))
    one.n_cw = np.concatenate((vd_a.n_cw[0], vd_b.n_cw[0]))
    panel_offset = vd_a.XA1.shape[1]
    strip_offset = vd_a.CS.shape[1]
    one.chordwise_breaks = np.concatenate((
        vd_a.chordwise_breaks[0],
        vd_b.chordwise_breaks[0] + panel_offset,
    ))
    one.spanwise_breaks = np.concatenate((
        vd_a.spanwise_breaks[0],
        vd_b.spanwise_breaks[0] + strip_offset,
    ))
    one.wing_areas = np.concatenate((vd_a.wing_areas[0], vd_b.wing_areas[0]))
    one.horizontal_tail = np.concatenate((vd_a.horizontal_tail[0], vd_b.horizontal_tail[0]))
    one.vortex_lift = np.concatenate((vd_a.vortex_lift[0], vd_b.vortex_lift[0]))
    one.surface_ID = np.concatenate((vd_a.surface_ID[0], 2 * vd_b.surface_ID[0]))
    one.surface_ID_full = np.concatenate((vd_a.surface_ID_full[0], 2 * vd_b.surface_ID_full[0]))
    one.symmetric_wings = np.array([1, 1], dtype=np.int32)
    one.vertical_wing = np.array([0, 0], dtype=np.int32)
    one.n_cp = int(np.ravel(vd_a.n_cp)[0] + np.ravel(vd_b.n_cp)[0])
    one.n_w = int(np.ravel(vd_a.n_w)[0] + np.ravel(vd_b.n_w)[0])
    one.n_f = 0
    one = postprocess.postprocess_vortex_distribution(one, Data())
    return assemble.assemble_vortex_distribution(one, 1)


def test_section_injection_targets_second_wing_without_shifting_first(monkeypatch):
    """The target wing's panel, strip and node slices account for prior surfaces."""
    Data, postprocess, generator, wing_generator, vlm = _load_pinned_vlm(monkeypatch)
    main_layout = _make_layout()
    tail_a = _make_layout(scale=0.8, camber_scale=0.7, x_offset=4.0, z_offset=1.0)
    tail_b = _make_layout(scale=0.9, camber_scale=0.3, x_offset=4.2, z_offset=1.1)
    settings = Data(
        leading_edge_suction_multiplier=1.0,
        use_surrogate=False,
        use_VORLAX_matrix_calculation=False,
        horizontal_tail_dynamic_pressure_ratio=1.0,
    )
    main_vd = _base_vortex_distribution(
        main_layout, settings, Data, postprocess, generator, wing_generator
    )
    tail_vd_a = _base_vortex_distribution(
        tail_a, settings, Data, postprocess, generator, wing_generator
    )
    tail_vd_b = _base_vortex_distribution(
        tail_b, settings, Data, postprocess, generator, wing_generator
    )
    base = _combine_two_symmetric_wing_vds(
        main_vd, tail_vd_a, Data, postprocess, generator
    )
    direct_b = _combine_two_symmetric_wing_vds(
        main_vd, tail_vd_b, Data, postprocess, generator
    )

    geometry = _make_geometry(main_layout, Data)
    tail_reference = section_reference_values(tail_a, symmetric=True)
    tail = Data()
    tail.tag = "horizontal_tail"
    tail.xz_plane_symmetric = True
    tail.vertical = False
    tail.yz_plane_symmetric = False
    tail.xy_plane_symmetric = False
    tail.areas = Data(reference=tail_reference["reference_area"])
    geometry.wings["horizontal_tail"] = tail

    fields0 = section_lattice_fields(
        base, geometry, {"horizontal_tail": tail_a}, settings
    )
    fields1 = section_lattice_fields(
        base, geometry, {"horizontal_tail": tail_b}, settings
    )
    for name, value in zip(vlm.LATTICE_FIELDS, fields0):
        np.testing.assert_allclose(value, base[name], rtol=1e-11, atol=1e-11)
    for name, value in zip(vlm.LATTICE_FIELDS, fields1):
        np.testing.assert_allclose(value, direct_b[name], rtol=1e-11, atol=1e-11)



def test_rcaide_analysis_hook_routes_all_vlm_calls_through_section_injector(monkeypatch):
    """The Mission analysis hook wraps RCAIDE's normal no-surrogate evaluator."""
    from cross_layout_morphing import attach_section_layouts_to_vlm_analysis

    Data, postprocess, generator, wing_generator, vlm = _load_pinned_vlm(monkeypatch)
    a = _make_layout()
    b = _make_layout(scale=1.12, camber_scale=0.4, x_offset=1.15, z_offset=0.58)
    settings = Data(
        use_surrogate=False,
        leading_edge_suction_multiplier=1.0,
        use_VORLAX_matrix_calculation=False,
        horizontal_tail_dynamic_pressure_ratio=1.0,
    )
    geometry = _make_geometry(a, Data)
    conditions = _conditions(Data)
    base_vd = _base_vortex_distribution(
        a, settings, Data, postprocess, generator, wing_generator
    )

    module_name = (
        "RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.evaluate_VLM"
    )
    evaluate_module = types.ModuleType(module_name)
    evaluate_module.VLM = vlm.VLM
    evaluate_module.evaluate_no_surrogate = (
        lambda state, active_settings, vehicle:
        evaluate_module.VLM(state, active_settings, vehicle)
    )
    monkeypatch.setitem(sys.modules, module_name, evaluate_module)

    analysis = Data()
    analysis.settings = settings
    analysis.process = Data(compute=Data(lift=Data(inviscid_wings=None)))

    def initialize(vehicle):
        analysis.vortex_distribution = base_vd
        return "initialized"

    analysis.initialize = initialize
    attach_section_layouts_to_vlm_analysis(
        analysis, {"main_wing": b}
    )
    assert analysis.initialize(geometry) == "initialized"
    np.testing.assert_allclose(
        geometry.wings["main_wing"].areas.reference,
        section_reference_values(b, symmetric=True)["reference_area"],
    )

    mission_hook_result = analysis.process.compute.lift.inviscid_wings(
        conditions, settings, geometry
    )
    expected_fields = section_lattice_fields(
        base_vd, geometry, {"main_wing": b}, settings
    )
    expected_vd = _replace_lattice_fields(
        base_vd, vlm.LATTICE_FIELDS, expected_fields, Data
    )
    direct_result = vlm.VLM(conditions, settings, geometry, VD=expected_vd)
    for key in ("CLift", "CDrag_induced", "CM", "CP", "gamma"):
        np.testing.assert_allclose(
            mission_hook_result[key], direct_result[key], rtol=2e-10, atol=2e-11
        )
