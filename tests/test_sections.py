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
