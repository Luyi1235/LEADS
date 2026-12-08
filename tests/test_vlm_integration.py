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
    generator.generate_vortex_distribution = lambda *args, **kwargs: None
    vlm = load_source(prefix + ".VLM", "VLM.py")
    return _Data, postprocess, generator, vlm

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

def _base_vortex_distribution(layout, settings, Data, postprocess, assemble):
    fields = section_mesh_fields(layout, symmetric=True)
    n_sw, n_cw = layout.eta.size - 1, layout.xi.size - 1
    n_strips, n_panels = 2 * n_sw, 2 * n_sw * n_cw
    n_nodes = 2 * (n_sw + 1) * (n_cw + 1)
    one = Data()
    for key, value in fields.items():
        one[key] = np.asarray(value)
    leading_edge = np.zeros(n_panels, dtype=bool)
    trailing_edge = np.zeros(n_panels, dtype=bool)
    strip_starts = np.arange(n_strips) * n_cw
    leading_edge[strip_starts] = True
    trailing_edge[strip_starts + n_cw - 1] = True
    one.leading_edge_indices = leading_edge
    one.trailing_edge_indices = trailing_edge
    one.panels_per_strip = np.full(n_panels, n_cw, dtype=np.int16)
    one.chordwise_panel_number = np.tile(np.arange(1, n_cw + 1), n_strips).astype(np.int16)
    one.exposed_leading_edge_flag = np.ones(n_strips, dtype=np.int8)
    one.chordwise_breaks = strip_starts.astype(np.int32)
    one.spanwise_breaks = np.array([0, n_sw], dtype=np.int32)
    one.n_sw = np.array([n_sw, n_sw], dtype=np.int16)
    one.n_cw = np.array([n_cw, n_cw], dtype=np.int16)
    one.n_cp = n_panels
    one.n_w, one.n_f = 2, 0
    one.symmetric_wings = np.array([1], dtype=np.int32)
    one.vertical_wing = np.array([0], dtype=np.int32)
    one.horizontal_tail = np.zeros(2, dtype=np.int8)
    one.vortex_lift = np.zeros(2, dtype=np.int8)
    one.surface_ID = np.concatenate((np.ones(n_panels // 2), -np.ones(n_panels // 2)))
    one.surface_ID_full = np.concatenate((np.ones(n_nodes // 2), -np.ones(n_nodes // 2)))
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
    Data, postprocess, generator, vlm = _load_pinned_vlm(monkeypatch)
    a = _make_layout()
    b = _make_layout(scale=1.15, camber_scale=0.45, x_offset=1.2, z_offset=0.6)
    settings = Data(
        leading_edge_suction_multiplier=1.0, use_surrogate=False,
        use_VORLAX_matrix_calculation=False, horizontal_tail_dynamic_pressure_ratio=1.0,
    )
    geometry = _make_geometry(a, Data)
    conditions = _conditions(Data)
    base_a = _base_vortex_distribution(a, settings, Data, postprocess, generator)
    direct_b = _base_vortex_distribution(b, settings, Data, postprocess, generator)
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

    Data, postprocess, generator, vlm = _load_pinned_vlm(monkeypatch)
    a = _make_layout()
    b = _make_layout(scale=1.15, camber_scale=0.45, x_offset=1.2, z_offset=0.6)
    settings = Data(
        leading_edge_suction_multiplier=1.0,
        use_surrogate=False,
        use_VORLAX_matrix_calculation=False,
        horizontal_tail_dynamic_pressure_ratio=1.0,
    )
    conditions = _conditions(Data)
    base_a = _base_vortex_distribution(a, settings, Data, postprocess, generator)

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
