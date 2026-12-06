import numpy as np
import pytest
from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch
from cross_layout_morphing.geometry.quality import PatchSeam
from cross_layout_morphing.geometry.tangents import (
    aircraft_seam_tangent_metrics, assert_aircraft_seam_tangents_compatible,
    compare_patch_seam_tangents,
)
from cross_layout_morphing.geometry.sections import SectionedSurface

def patch(x0, dx):
    span=np.linspace(0.0,1.0,4); curve=np.linspace(0.0,1.0,4)
    s,c=np.meshgrid(span,curve,indexing="ij")
    return SectionedSurface(span,curve,np.stack((x0+dx*s,c,np.zeros_like(s)),axis=-1))

def aircraft(dx_b=1.0):
    return AircraftGeometry({
        "a":SurfacePatch("a","wing",patch(0.0,1.0)),
        "b":SurfacePatch("b","wing",patch(1.0,dx_b)),
    })

def seam():
    return PatchSeam("ab","a","span_end","b","span_start",c1_required=True)

def test_matching_first_derivatives_are_c1_compatible():
    report=compare_patch_seam_tangents(aircraft(),seam())
    assert report.is_c1_compatible
    assert report.maximum_derivative_mismatch == pytest.approx(0.0)
    assert report.maximum_tangent_angle_error_degrees == pytest.approx(0.0)

def test_mismatched_derivative_magnitude_fails_c1_gate():
    geometry=aircraft(dx_b=2.0)
    report=compare_patch_seam_tangents(geometry,seam())
    assert not report.is_c1_compatible
    assert report.maximum_relative_mismatch > 0.0
    with pytest.raises(ValueError,match="C1-incompatible"):
        assert_aircraft_seam_tangents_compatible(geometry,{"ab":seam()})

def test_g1_direction_and_c1_scaling_are_reported_separately():
    geometry=aircraft(dx_b=2.0)
    report=compare_patch_seam_tangents(geometry,seam())
    assert report.maximum_tangent_angle_error_degrees == pytest.approx(0.0)
    assert not report.is_c1_compatible

def test_aircraft_report_validates_seam_mapping_key():
    with pytest.raises(ValueError,match="mapping key"):
        aircraft_seam_tangent_metrics(aircraft(),{"wrong":seam()})


def test_nonuniform_mesh_uses_second_order_boundary_derivatives():
    span_a = np.array([0.0, 0.2, 1.0])
    span_b = np.array([0.0, 0.7, 1.0])
    curve = np.array([0.0, 0.5, 1.0])
    sa, ca = np.meshgrid(span_a, curve, indexing="ij")
    sb, cb = np.meshgrid(span_b, curve, indexing="ij")
    points_a = np.stack((sa ** 2, ca, np.zeros_like(sa)), axis=-1)
    points_b = np.stack((1.0 + 2.0 * sb - sb ** 2, cb, np.zeros_like(sb)), axis=-1)
    geometry = AircraftGeometry({
        "a": SurfacePatch("a", "wing", SectionedSurface(span_a, curve, points_a)),
        "b": SurfacePatch("b", "wing", SectionedSurface(span_b, curve, points_b)),
    })
    report = compare_patch_seam_tangents(geometry, seam())
    assert report.is_c1_compatible
    assert report.maximum_derivative_mismatch == pytest.approx(0.0, abs=1.0e-12)


def test_differentiable_c1_residual_and_nondimensional_penalty():
    from cross_layout_morphing.geometry.tangents import (
        aircraft_seam_tangent_residuals,
        seam_tangent_penalty,
    )

    geometry = aircraft(dx_b=2.0)
    residuals = aircraft_seam_tangent_residuals(
        {key: patch.surface.points for key, patch in geometry.patches.items()},
        geometry,
        {"ab": seam()},
    )
    np.testing.assert_allclose(residuals["ab"][:, 0], 1.0, atol=1.0e-12)
    np.testing.assert_allclose(residuals["ab"][:, 1:], 0.0, atol=1.0e-12)
    penalty = seam_tangent_penalty(
        {key: patch.surface.points for key, patch in geometry.patches.items()},
        geometry,
        {"ab": seam()},
        length_scale=2.0,
    )
    assert penalty == pytest.approx(0.25)


def test_non_required_symmetry_seam_is_excluded_from_c1_penalty():
    from cross_layout_morphing.geometry.tangents import seam_tangent_penalty

    geometry = aircraft(dx_b=2.0)
    symmetry = PatchSeam(
        "ab", "a", "span_end", "b", "span_start", c1_required=False
    )
    penalty = seam_tangent_penalty(
        {key: patch.surface.points for key, patch in geometry.patches.items()},
        geometry,
        {"ab": symmetry},
    )
    assert penalty == pytest.approx(0.0)


def test_minimum_displacement_projection_enforces_discrete_c1():
    from cross_layout_morphing.geometry.constraints import (
        project_aircraft_seam_tangents,
        seam_tangent_projection_metrics,
    )

    geometry = aircraft(dx_b=2.0)
    points = {
        key: patch.surface.points
        for key, patch in geometry.patches.items()
    }
    projected = project_aircraft_seam_tangents(
        points, geometry, {"ab": seam()}
    )
    projected_geometry = AircraftGeometry({
        key: SurfacePatch(
            key,
            patch.role,
            SectionedSurface(
                patch.surface.span_eta,
                patch.surface.curve_eta,
                np.asarray(projected[key]),
                name=f"{key}_projected",
            ),
            patch.parent_id,
        )
        for key, patch in geometry.patches.items()
    })
    report = compare_patch_seam_tangents(projected_geometry, seam())
    assert report.is_c1_compatible
    assert report.maximum_derivative_mismatch == pytest.approx(0.0, abs=1.0e-11)

    correction = seam_tangent_projection_metrics(
        points, projected, geometry, {"ab": seam()}
    )["ab"]
    assert correction.maximum_mismatch_before == pytest.approx(1.0)
    assert correction.maximum_mismatch_after < 1.0e-11
    assert correction.maximum_interior_point_correction > 0.0


def test_c1_projection_rejects_overlapping_correction_bands():
    from cross_layout_morphing.geometry.constraints import (
        project_aircraft_seam_tangents,
    )

    span = np.linspace(0.0, 1.0, 5)
    curve = np.linspace(0.0, 1.0, 4)
    s, c = np.meshgrid(span, curve, indexing="ij")
    surface = SectionedSurface(
        span, curve, np.stack((s, c, np.zeros_like(s)), axis=-1)
    )
    geometry = AircraftGeometry({
        "a": SurfacePatch("a", "wing", surface),
        "b": SurfacePatch("b", "wing", surface),
        "c": SurfacePatch("c", "wing", surface),
    })
    seams = {
        "ab": PatchSeam("ab", "a", "span_start", "b", "span_start"),
        "ac": PatchSeam("ac", "a", "span_end", "c", "span_end"),
    }
    points = {key: surface.points for key in geometry.patch_ids}
    with pytest.raises(ValueError, match="overlapping two-layer correction bands"):
        project_aircraft_seam_tangents(points, geometry, seams)
