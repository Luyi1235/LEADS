import numpy as np
import pytest

from cross_layout_morphing import (
    assert_compatible_grids, assert_geometry_valid, blend_layouts,
    geometry_validity, make_section_layout, resample_layout, surface_mesh,
)


def make_layout(scale=1.0, camber_scale=1.0):
    eta, xi = np.array([0.0, 0.5, 1.0]), np.linspace(0.0, 1.0, 5)
    camber = np.tile(0.04 * np.sin(np.pi * xi), (eta.size, 1)) * camber_scale
    return make_section_layout(
        span=8.0 * scale, root_chord=3.0 * scale, origin=[1.0, 2.0, 0.5],
        eta=eta, xi=xi, chord_ratio=[1.0, 0.75, 0.5],
        leading_edge_x=[0.0, 0.04, 0.1], leading_edge_z=[0.0, 0.01, 0.03],
        twist=np.deg2rad([2.0, 0.0, -1.0]), camber=camber,
    )


def test_blend_endpoints_and_midpoint():
    a, b = make_layout(), make_layout(1.25, 0.5)
    assert_compatible_grids(a, b)
    a0, b1, mid = blend_layouts(a, b, 0.0), blend_layouts(a, b, 1.0), blend_layouts(a, b, 0.5)
    np.testing.assert_allclose(a0.span, a.span)
    np.testing.assert_allclose(b1.root_chord, b.root_chord)
    np.testing.assert_allclose(mid.span, 0.5 * (a.span + b.span))
    np.testing.assert_allclose(mid.camber, 0.5 * (a.camber + b.camber))


def test_resample_produces_requested_fixed_shape():
    source = make_layout()
    sampled = resample_layout(source, np.linspace(0.0, 1.0, 7), np.linspace(0.0, 1.0, 9))
    assert sampled.eta.shape == (7,)
    assert sampled.xi.shape == (9,)
    assert sampled.camber.shape == (7, 9)
    np.testing.assert_allclose(sampled.chord_ratio[[0, -1]], source.chord_ratio[[0, -1]])


def test_surface_mesh_has_fixed_topology_and_expected_coordinates():
    mesh = surface_mesh(make_layout())
    assert mesh.shape == (3, 5, 3)
    np.testing.assert_allclose(mesh[0, 0, 1], 2.0)
    np.testing.assert_allclose(mesh[-1, 0, 1], 10.0)
    np.testing.assert_allclose(mesh[0, 0, 0], 1.0)
    assert np.isfinite(mesh).all()


def test_invalid_chord_is_reported():
    invalid = make_layout()._replace(chord_ratio=np.array([1.0, 0.5, -0.1]))
    assert not bool(geometry_validity(invalid)["positive_chord"])
    with pytest.raises(ValueError, match="positive_chord"):
        assert_geometry_valid(invalid)


def test_incompatible_grids_are_rejected():
    a = make_layout()
    b = make_layout()._replace(eta=np.array([0.0, 0.4, 1.0]))
    with pytest.raises(ValueError, match="eta grids"):
        assert_compatible_grids(a, b)


def test_jax_derivative_matches_central_finite_difference():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    a, b = make_layout(), make_layout(1.2, 0.4)

    def objective(fraction):
        morphed = blend_layouts(a, b, fraction, xp=jnp)
        return jnp.sum(surface_mesh(morphed, xp=jnp) ** 2)

    fraction, step = 0.37, 1e-5
    automatic = float(jax.jit(jax.grad(objective))(fraction))
    finite_difference = float((objective(fraction + step) - objective(fraction - step)) / (2.0 * step))
    np.testing.assert_allclose(automatic, finite_difference, rtol=2e-5, atol=2e-4)


def test_jax_jit_resampling_keeps_static_output_shape():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    source = make_layout()
    compiled = jax.jit(lambda eta, xi: resample_layout(source, eta, xi, xp=jnp).camber)
    result = compiled(jnp.linspace(0.0, 1.0, 7), jnp.linspace(0.0, 1.0, 9))
    assert result.shape == (7, 9)


def test_rcaide_adapter_uses_upstream_segment_conventions(monkeypatch):
    import sys
    import types
    from types import SimpleNamespace

    from cross_layout_morphing.rcaide_adapter import from_rcaide_wing

    package_names = [
        "RCAIDE", "RCAIDE.Library", "RCAIDE.Library.Methods",
        "RCAIDE.Library.Methods.Aerodynamics",
        "RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method",
        "RCAIDE.Library.Methods.Geometry",
        "RCAIDE.Library.Methods.Geometry.Planform",
    ]
    for name in package_names:
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)

    airfoil_module = types.ModuleType(
        "RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_wing_vortex_distribution"
    )
    def interpolated_airfoil_points(_a, _b, n):
        x = np.linspace(0.0, 1.0, n)
        return np.tile(x, (n, 1)), np.tile(0.02 * np.sin(np.pi * x), (n, 1))
    def airfoil_points_at(points, local_fraction, n):
        index = min(int(local_fraction * n), n - 1)
        return points[0][index], points[1][index]
    airfoil_module.interpolated_airfoil_points = interpolated_airfoil_points
    airfoil_module.airfoil_points_at = airfoil_points_at
    monkeypatch.setitem(sys.modules, airfoil_module.__name__, airfoil_module)

    sweep_module = types.ModuleType("RCAIDE.Library.Methods.Geometry.Planform.convert_sweep")
    sweep_module.convert_sweep_segments = lambda *_args, **_kwargs: 0.2
    monkeypatch.setitem(sys.modules, sweep_module.__name__, sweep_module)

    def segment(eta, chord, twist):
        return SimpleNamespace(
            percent_span_location=eta, root_chord_percent=chord, twist=twist,
            sweeps=SimpleNamespace(leading_edge=0.2, quarter_chord=None),
            origin=[[0.0, 0.0, 0.0]], dihedral_outboard=0.05, airfoil=None,
        )
    wing = SimpleNamespace(
        vertical=False, yz_plane_symmetric=False, xy_plane_symmetric=False,
        xz_plane_symmetric=True, spans=SimpleNamespace(projected=10.0),
        chords=SimpleNamespace(root=2.0), origin=[[1.0, 2.0, 3.0]],
        segments=[segment(0.0, 1.0, 0.0), segment(1.0, 0.5, 0.1)],
        control_surfaces=[],
    )
    layout = from_rcaide_wing(wing, eta=[0.0, 0.5, 1.0], xi=[0.0, 0.5, 1.0])
    np.testing.assert_allclose(layout.span, 5.0)
    np.testing.assert_allclose(layout.chord_ratio, [1.0, 0.75, 0.5])
    np.testing.assert_allclose(layout.twist, [0.0, 0.05, 0.1])
    np.testing.assert_allclose(layout.origin, [1.0, 2.0, 3.0])
    assert layout.camber.shape == (3, 3)


def test_rcaide_adapter_rejects_unrepresented_control_surfaces():
    from types import SimpleNamespace
    from cross_layout_morphing.rcaide_adapter import from_rcaide_wing

    wing = SimpleNamespace(
        vertical=False, yz_plane_symmetric=False, xy_plane_symmetric=False,
        control_surfaces=[object()],
    )
    with pytest.raises(NotImplementedError, match="control surfaces"):
        from_rcaide_wing(wing, eta=[0.0, 1.0], xi=[0.0, 1.0])


def test_section_mesh_fields_match_rcaide_panel_order_and_mirroring():
    from cross_layout_morphing import section_mesh_fields, section_reference_values

    layout = make_layout(scale=1.0)
    fields = section_mesh_fields(layout, symmetric=True)
    assert fields["XA1"].shape == (16,)
    assert fields["X"].shape == (30,)
    assert fields["CS"].shape == (4,)
    assert fields["DY"].shape == (4,)
    np.testing.assert_allclose(fields["Y"][:15], np.repeat([2.0, 6.0, 10.0], 5))
    np.testing.assert_allclose(fields["Y"][15:], np.repeat([-2.0, -6.0, -10.0], 5))
    np.testing.assert_allclose(fields["wing_areas"], [18.0, 18.0])
    np.testing.assert_allclose(fields["CS"], [2.625, 1.875, 2.625, 1.875])
    assert fields["XCH"].shape == (16,)

    references = section_reference_values(layout, symmetric=True)
    np.testing.assert_allclose(references["reference_area"], 36.0)
    np.testing.assert_allclose(references["reference_span"], 16.0)
    np.testing.assert_allclose(references["reference_chord"], 7.0 / 3.0)


def test_vlm_grid_validation_rejects_nonuniform_chordwise_spacing():
    from cross_layout_morphing import validate_section_layout_for_vlm

    layout = make_layout()
    bad = layout._replace(xi=np.array([0.0, 0.15, 0.55, 0.8, 1.0]))
    with pytest.raises(ValueError, match="uniform"):
        validate_section_layout_for_vlm(bad)

    invalid_chord = layout._replace(chord_ratio=np.array([1.0, 0.5, -0.1]))
    with pytest.raises(ValueError, match="positive_chord"):
        validate_section_layout_for_vlm(invalid_chord)


def test_inject_section_layout_updates_geometry_but_preserves_vlm_topology(monkeypatch):
    import sys
    import types
    from types import SimpleNamespace

    from cross_layout_morphing import inject_section_layouts_into_vortex_distribution

    class Data(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    calls = []
    def postprocess(one_case, settings):
        calls.append((one_case, settings))
        one_case["postprocessed_marker"] = np.array([1])
        return one_case

    def assemble(one_case, n_cases):
        assembled = Data()
        for key, value in one_case.items():
            array = np.asarray(value)
            if key == "normals":
                assembled[key] = np.repeat(array[None, :, :], n_cases, axis=0)
            elif array.ndim == 0:
                assembled[key] = np.repeat(array.reshape(1, 1), n_cases, axis=0)
            else:
                assembled[key] = np.repeat(array[None, ...], n_cases, axis=0)
        return assembled

    for name in [
        "RCAIDE", "RCAIDE.Framework", "RCAIDE.Framework.Core",
        "RCAIDE.Library", "RCAIDE.Library.Methods",
        "RCAIDE.Library.Methods.Aerodynamics",
        "RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method",
    ]:
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["RCAIDE.Framework.Core"].Data = Data

    generator_module = types.ModuleType(
        "RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution"
    )
    generator_module.assemble_vortex_distribution = assemble
    monkeypatch.setitem(sys.modules, generator_module.__name__, generator_module)

    post_module = types.ModuleType(
        "RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.postprocess_vortex_distribution"
    )
    post_module.postprocess_vortex_distribution = postprocess
    monkeypatch.setitem(sys.modules, post_module.__name__, post_module)

    panel_fields = [
        "XA1", "YA1", "ZA1", "XA2", "YA2", "ZA2",
        "XB1", "YB1", "ZB1", "XB2", "YB2", "ZB2",
        "XAH", "YAH", "ZAH", "XBH", "YBH", "ZBH", "XCH", "YCH", "ZCH",
        "XAC", "YAC", "ZAC", "XBC", "YBC", "ZBC",
        "XC", "YC", "ZC",
    ]
    vd = Data()
    for name in panel_fields:
        vd[name] = np.zeros((2, 8))
    for name in ("X", "Y", "Z"):
        vd[name] = np.zeros((2, 18))
    for name in ("CS", "DY"):
        vd[name] = np.zeros((2, 4))
    vd["wing_areas"] = np.zeros((2, 2))
    vd["normals"] = np.zeros((2, 8, 3))
    vd["n_sw"] = np.array([[2, 2], [2, 2]])
    vd["n_cw"] = np.array([[2, 2], [2, 2]])
    vd["leading_edge_indices"] = np.array([[True, False, True, False, True, False, True, False]] * 2)
    vd["trailing_edge_indices"] = np.array([[False, True, False, True, False, True, False, True]] * 2)
    vd["panels_per_strip"] = np.full((2, 8), 2)
    vd["chordwise_breaks"] = np.array([[0, 2, 4, 6]] * 2)
    vd["spanwise_breaks"] = np.array([[0, 2]] * 2)

    wing = SimpleNamespace(
        tag="main_wing", vertical=False, xz_plane_symmetric=True,
        yz_plane_symmetric=False, xy_plane_symmetric=False, control_surfaces=[],
    )
    geometry = SimpleNamespace(wings=[wing])
    settings = SimpleNamespace()
    full_layout = make_layout()
    two_panel_layout = full_layout._replace(
        xi=np.array([0.0, 0.5, 1.0]),
        camber=full_layout.camber[:, [0, 2, 4]],
    )
    result = inject_section_layouts_into_vortex_distribution(
        vd, geometry, {"main_wing": two_panel_layout}, settings
    )

    assert len(calls) == 1
    assert result["XA1"].shape == (2, 8)
    assert result["X"].shape == (2, 18)
    for case in range(2):
        np.testing.assert_allclose(result["Y"][case, :9], np.repeat([2.0, 6.0, 10.0], 3))
        np.testing.assert_allclose(result["Y"][case, 9:], np.repeat([-2.0, -6.0, -10.0], 3))
        np.testing.assert_allclose(result["wing_areas"][case], [18.0, 18.0])
    assert np.any(result["XCH"] != 0.0)
    np.testing.assert_array_equal(result["n_sw"], vd["n_sw"])
    np.testing.assert_array_equal(result["n_cw"], vd["n_cw"])
    np.testing.assert_array_equal(result["leading_edge_indices"], vd["leading_edge_indices"])
    assert result["postprocessed_marker"][0, 0] == 1


def test_section_mesh_fields_has_jax_gradient():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from cross_layout_morphing import section_mesh_fields

    a, b = make_layout(), make_layout(1.2, 0.4)
    def objective(fraction):
        layout = blend_layouts(a, b, fraction, xp=jnp)
        fields = section_mesh_fields(layout, symmetric=True, xp=jnp)
        return jnp.sum(fields["XA1"] ** 2) + jnp.sum(fields["YAH"] ** 2)

    fraction, step = 0.37, 1e-5
    automatic = float(jax.jit(jax.grad(objective))(fraction))
    finite_difference = float((objective(fraction + step) - objective(fraction - step)) / (2.0 * step))
    np.testing.assert_allclose(automatic, finite_difference, rtol=2e-5, atol=2e-4)



def test_section_lattice_runs_pinned_rcaide_postprocessor(monkeypatch):
    """Exercise the real upstream postprocessor without importing all RCAIDE dependencies."""
    import importlib.util
    import sys
    import types
    from pathlib import Path

    from cross_layout_morphing import section_mesh_fields

    core = types.ModuleType("RCAIDE.Framework.Core")
    def array_namespace(*values):
        for value in values:
            if type(value).__module__.startswith(("jax", "jaxlib")):
                import jax.numpy as jnp
                return jnp
        return np
    core.array_namespace = array_namespace

    for name in ("RCAIDE", "RCAIDE.Framework"):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(sys.modules, "RCAIDE.Framework.Core", core)

    upstream_file = (
        Path(__file__).parents[1]
        / "upstream" / "RCAIDE_LEADS" / "RCAIDE" / "Library" / "Methods"
        / "Aerodynamics" / "Vortex_Lattice_Method"
        / "postprocess_vortex_distribution.py"
    )
    if not upstream_file.is_file():
        pytest.skip("pinned RCAIDE submodule is not checked out")

    spec = importlib.util.spec_from_file_location("leads_pinned_postprocess", upstream_file)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)

    class Data(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    layout = make_layout()
    fields = section_mesh_fields(layout, symmetric=True)
    vd = Data(fields)
    n_panels = fields["XA1"].shape[0]
    n_chordwise = layout.xi.shape[0] - 1
    leading_edge = np.zeros(n_panels, dtype=bool)
    trailing_edge = np.zeros(n_panels, dtype=bool)
    leading_edge[::n_chordwise] = True
    trailing_edge[n_chordwise - 1::n_chordwise] = True
    vd.leading_edge_indices = leading_edge
    vd.trailing_edge_indices = trailing_edge
    vd.panels_per_strip = np.full(n_panels, n_chordwise, dtype=np.int16)

    result = upstream.postprocess_vortex_distribution(vd, settings=types.SimpleNamespace())
    assert result.normals.shape == (n_panels, 3)
    assert result.chord_lengths.shape == (1, n_panels)
    assert result.tangent_incidence_angle.shape == (n_panels,)
    assert result.D.shape == (4,)
    assert np.isfinite(result.normals).all()
    np.testing.assert_allclose(np.linalg.norm(result.normals, axis=1), 1.0, atol=1e-10)



def test_section_lattice_fields_are_jittable_through_real_rcaide_postprocess(monkeypatch):
    import importlib.util
    import sys
    import types
    from pathlib import Path

    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from cross_layout_morphing import section_lattice_fields, section_mesh_fields

    class Data(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    def array_namespace(*values):
        for value in values:
            if type(value).__module__.startswith(("jax", "jaxlib")) or hasattr(value, "aval"):
                return jnp
        return np

    core = types.ModuleType("RCAIDE.Framework.Core")
    core.Data = Data
    core.array_namespace = array_namespace
    for name in [
        "RCAIDE", "RCAIDE.Framework", "RCAIDE.Library",
        "RCAIDE.Library.Methods", "RCAIDE.Library.Methods.Aerodynamics",
        "RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method",
    ]:
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(sys.modules, "RCAIDE.Framework.Core", core)

    upstream_file = (
        Path(__file__).parents[1]
        / "upstream" / "RCAIDE_LEADS" / "RCAIDE" / "Library" / "Methods"
        / "Aerodynamics" / "Vortex_Lattice_Method"
        / "postprocess_vortex_distribution.py"
    )
    if not upstream_file.is_file():
        pytest.skip("pinned RCAIDE submodule is not checked out")
    spec = importlib.util.spec_from_file_location(
        "RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.postprocess_vortex_distribution",
        upstream_file,
    )
    post_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(post_module)
    monkeypatch.setitem(sys.modules, spec.name, post_module)

    def assemble(one_case, n_cases):
        assembled = Data()
        for key, value in one_case.items():
            xp = array_namespace(value)
            value = xp.asarray(value)
            if key == "normals":
                assembled[key] = xp.repeat(value[None, :, :], n_cases, axis=0)
            elif value.ndim == 0:
                assembled[key] = xp.repeat(value.reshape(1, 1), n_cases, axis=0)
            else:
                assembled[key] = xp.repeat(value[None, ...], n_cases, axis=0)
        return assembled

    generator_module = types.ModuleType(
        "RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution"
    )
    generator_module.assemble_vortex_distribution = assemble
    monkeypatch.setitem(sys.modules, generator_module.__name__, generator_module)

    full_a, full_b = make_layout(), make_layout(1.2, 0.4)
    def to_two_chord_panels(layout):
        return layout._replace(
            xi=np.array([0.0, 0.5, 1.0]),
            camber=layout.camber[:, [0, 2, 4]],
        )
    a, b = to_two_chord_panels(full_a), to_two_chord_panels(full_b)
    base_fields = section_mesh_fields(a, symmetric=True)
    vd = Data()
    for name, value in base_fields.items():
        vd[name] = value[None, :]
    n_panels = base_fields["XA1"].shape[0]
    vd.normals = np.zeros((1, n_panels, 3))
    n_chordwise = 2
    leading_edge = np.zeros(n_panels, dtype=bool)
    trailing_edge = np.zeros(n_panels, dtype=bool)
    leading_edge[::n_chordwise] = True
    trailing_edge[n_chordwise - 1::n_chordwise] = True
    vd.leading_edge_indices = leading_edge
    vd.trailing_edge_indices = trailing_edge
    vd.panels_per_strip = np.full(n_panels, n_chordwise, dtype=np.int16)
    vd.n_sw = np.array([[2, 2]])
    vd.n_cw = np.array([[2, 2]])

    wing = types.SimpleNamespace(
        tag="main_wing", vertical=False, xz_plane_symmetric=True,
        yz_plane_symmetric=False, xy_plane_symmetric=False, control_surfaces=[],
    )
    geometry = types.SimpleNamespace(wings=[wing])
    settings = types.SimpleNamespace()

    def objective(fraction):
        current = blend_layouts(a, b, fraction, xp=jnp)
        fields = section_lattice_fields(
            vd, geometry, {"main_wing": current}, settings,
            field_names=("XA1", "XCH", "normals", "wing_areas"),
        )
        return (
            jnp.sum(fields[0] ** 2)
            + jnp.sum(fields[1] ** 2)
            + jnp.sum(fields[2] ** 2)
            + jnp.sum(fields[3] ** 2)
        )

    fraction, step = 0.37, 1e-5
    automatic = float(jax.jit(jax.grad(objective))(fraction))
    finite_difference = float(
        (objective(fraction + step) - objective(fraction - step)) / (2.0 * step)
    )
    np.testing.assert_allclose(automatic, finite_difference, rtol=3e-5, atol=3e-4)
