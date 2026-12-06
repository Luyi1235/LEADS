import numpy as np
import pytest

from cross_layout_morphing.optimization.matched_lift import (
    LiftTargetUnreachable, solve_matched_lift, search_matched_lift_candidates,
)
from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch
from cross_layout_morphing.geometry.sections import SectionedSurface
from cross_layout_morphing.geometry.twist import apply_endpoint_preserving_tip_twist


def test_matched_lift_uses_area_not_coefficient():
    def evaluate(angle):
        return dict(CLift=0.1*angle, CDrag_induced=0.01+0.001*angle**2,
                    CM=0.1, reference_area=200)
    r = solve_matched_lift(evaluate, 70)
    assert r.angle_of_attack_deg == pytest.approx(3.5)
    assert r.lift_area_m2 == pytest.approx(70)
    assert r.induced_drag_area_m2 == pytest.approx(4.45)


def test_nonlinear_root_and_infeasible_target():
    def evaluate(angle):
        return dict(CLift=np.sin(np.deg2rad(angle)), CDrag_induced=.01,
                    CM=0, reference_area=200)
    r = solve_matched_lift(evaluate, 20)
    assert abs(r.lift_error_m2) <= 1e-3
    with pytest.raises(LiftTargetUnreachable):
        solve_matched_lift(evaluate, 100)


def test_invalid_solver_output_and_inputs():
    with pytest.raises(RuntimeError, match="Nonfinite"):
        solve_matched_lift(lambda x: dict(CLift=np.nan, CDrag_induced=.01,
                                         CM=0, reference_area=10), 1)
    with pytest.raises(ValueError):
        solve_matched_lift(lambda x: {}, -1)


def test_search_retains_failures_and_deduplicates_endpoints():
    def design(a, t):
        return dict(feasible=False, reason="collision") if t < 0 else dict(
            feasible=True, induced_drag_area_m2=1+(a-.5)**2+(t-2)**2)
    result = search_matched_lift_candidates(design, [0,.5,1], [-2,2])
    assert result["candidate_count"] == 5
    assert result["feasible_count"] == 4
    assert result["best"]["morph_fraction"] == .5
    assert result["best"]["tip_twist_design_deg"] == 2
    assert result["best_zero_twist"]["tip_twist_design_deg"] == 0
    assert search_matched_lift_candidates(lambda a,t: {"feasible":False}, [0], [0])["best"] is None


def _geometry():
    span, curve = np.linspace(0,1,7), np.linspace(0,1,5)
    y,x = np.meshgrid(span, curve, indexing="ij")
    patches = {}
    for side, sign in (("positive",1), ("negative",-1)):
        key = "outer_wing:"+side
        p = np.stack([x,sign*(1+y),np.zeros_like(x)],axis=-1)
        patches[key] = SurfacePatch(patch_id=key, role="outer_wing",
                                    surface=SectionedSurface(span,curve,p))
    return AircraftGeometry(patches)


def test_twist_preserves_endpoints_seam_and_symmetry():
    g = _geometry()
    points = {k:p.surface.points for k,p in g.patches.items()}
    for alpha in (0,1):
        result = apply_endpoint_preserving_tip_twist(points,g,alpha,2)
        for k in points:
            np.testing.assert_array_equal(result[k],points[k])
    result = apply_endpoint_preserving_tip_twist(points,g,.5,2)
    for k in points:
        np.testing.assert_array_equal(result[k][:3],points[k][:3])
        np.testing.assert_allclose(result[k][...,1], points[k][...,1])
        np.testing.assert_allclose(result[k][:,1], points[k][:,1])
        np.testing.assert_allclose(np.linalg.norm(result[k][:,-1]-result[k][:,0],axis=1),1)
    a,b = result["outer_wing:positive"],result["outer_wing:negative"]
    np.testing.assert_allclose(a[...,0],b[...,0])
    np.testing.assert_allclose(a[...,2],b[...,2])
    assert a[-1,-1,2] == pytest.approx(-.75*np.sin(np.deg2rad(2)))


def test_twist_jax_gradient():
    jax=pytest.importorskip("jax")
    jnp=pytest.importorskip("jax.numpy")
    g=_geometry()
    points={k:jnp.asarray(p.surface.points) for k,p in g.patches.items()}
    def f(t):
        return apply_endpoint_preserving_tip_twist(points,g,.5,t,xp=jnp)["outer_wing:positive"][-1,-1,2]
    assert float(jax.grad(f)(0.)) == pytest.approx(-.75*np.pi/180, rel=1e-5)
