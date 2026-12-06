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
    span=np.linspace(0.0,1.0,3); curve=np.linspace(0.0,1.0,4)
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
