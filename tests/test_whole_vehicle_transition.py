import numpy as np
import pytest

from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch
from cross_layout_morphing.geometry.sections import SectionedSurface
from cross_layout_morphing.reference_cases.whole_vehicle_transition import (
    align_737_bwb_whole_vehicle,
)


def inventory(bwb=False):
    patches = {}
    def add(tag, role, sides, offset, vortex=False):
        eta = np.linspace(0, 1, 4)
        s, c = np.meshgrid(eta, eta, indexing="ij")
        for side in sides:
            sign = 1 if side == "positive" else -1
            points = np.stack((c + offset, sign * (s + offset),
                               0.1 * c), axis=-1)
            key = f"{tag}:{side}"
            patches[key] = SurfacePatch(
                key, role, SectionedSurface(eta, eta, points),
                component_id=tag, side=side, symmetric=len(sides)==2,
                vortex_lift=vortex,
            )
    both = ("positive", "negative")
    add("wing:main_wing", "blended_wing_body" if bwb else "wing", both,
        2 if bwb else 0, vortex=bwb)
    if bwb:
        add("wing:twin", "vertical_tail", both, 4)
    else:
        add("wing:horizontal", "horizontal_tail", both, 5)
        add("wing:central", "vertical_tail", ("positive",), 6)
        add("fuselage:body", "fuselage_vlm_surface", both, 7)
    return AircraftGeometry(patches)


def test_whole_inventory_and_native_recovery():
    a, b = inventory(), inventory(True)
    pair = align_737_bwb_whole_vehicle(a, b)
    assert len(pair.source.patch_ids) == 9
    assert pair.appendage_correspondences["central_fin:positive"].target_patch_ids == (
        "twin_fin:positive", "twin_fin:negative"
    )
    assert pair.source.patch_ids == pair.target.patch_ids
    for layout, original in (("737", a), ("BWB", b)):
        recovered = pair.native_endpoint(layout)
        assert recovered.patch_ids == original.patch_ids
        for key, patch in recovered.patches.items():
            expected = original.patches[key]
            for attr in ("role", "component_id", "side", "symmetric", "vortex_lift"):
                assert getattr(patch, attr) == getattr(expected, attr)
            np.testing.assert_allclose(patch.surface.points, expected.surface.points)
    with pytest.raises(ValueError, match="layout"):
        pair.native_endpoint("middle")


def test_birth_death_without_duplicate_fin_or_coordinate_collapse():
    pair = align_737_bwb_whole_vehicle(inventory(), inventory(True))
    a, mid, b = (pair.evaluate(alpha) for alpha in (0., .5, 1.))
    assert sum(w == 1 for w in a.activation_weights.values()) == 7
    assert sum(w == 1 for w in b.activation_weights.values()) == 4
    for key in ("twin_fin:positive", "twin_fin:negative"):
        assert [x.activation_weights[key] for x in (a, mid, b)] == [0, .5, 1]
    for key in ("central_fin:positive", "horizontal_tail:positive", "body_plane:negative"):
        assert [x.activation_weights[key] for x in (a, mid, b)] == [1, .5, 0]

    # The central fin fades into a target proxy blended from the twin fins.
    np.testing.assert_allclose(
        a.points["central_fin:positive"][0, 0],
        b.points["central_fin:positive"][0, 0],
    )
    # Each twin-fin source proxy is transferred into its target root frame.
    for side in ("positive", "negative"):
        key = f"twin_fin:{side}"
        np.testing.assert_allclose(a.points[key][0, 0], b.points[key][0, 0])

    from cross_layout_morphing.geometry.quality import surface_quality_metrics
    from cross_layout_morphing.geometry.sections import SectionedSurface
    for state in (a, mid, b):
        for key, points in state.points.items():
            grid = pair.source.patches[key].surface
            metrics = surface_quality_metrics(
                SectionedSurface(grid.span_eta, grid.curve_eta, points)
            )
            assert metrics.is_valid, f"degenerate proxy {key}"

    np.testing.assert_allclose(mid.points["main:positive"],
                               (a.points["main:positive"] + b.points["main:positive"])/2)


def test_unmapped_native_patch_is_rejected():
    a = inventory()
    patches = dict(a.patches)
    template = patches["wing:central:positive"]
    from dataclasses import replace
    patches["extra"] = replace(template, patch_id="extra", role="wing")
    with pytest.raises(ValueError, match="cover each native patch"):
        align_737_bwb_whole_vehicle(AircraftGeometry(patches), inventory(True))


def test_whole_transition_jax():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    pair = align_737_bwb_whole_vehicle(inventory(), inventory(True))
    def objective(alpha):
        state = pair.evaluate(alpha, xp=jnp)
        return sum(state.activation_weights[k] * jnp.mean(p**2)
                   for k, p in state.points.items())
    x, h = .43, .001
    fd = (float(objective(x+h)) - float(objective(x-h))) / (2*h)
    np.testing.assert_allclose(jax.jit(jax.grad(objective))(x), fd, rtol=.003, atol=.003)
