import numpy as np
import pytest

from cross_layout_morphing.geometry.aircraft import AircraftGeometry, SurfacePatch
from cross_layout_morphing.geometry.constraints import (
    constrain_aircraft_seams,
    seam_constrained_morph_points,
    seam_constraint_correction_metrics,
)
from cross_layout_morphing.geometry.quality import PatchSeam, aircraft_seam_metrics
from cross_layout_morphing.geometry.sections import SectionedSurface


def make_aircraft(seam_gap=0.0, *, curve_grid=None):
    span = np.linspace(0.0, 1.0, 3)
    curve = np.linspace(0.0, 1.0, 5) if curve_grid is None else np.asarray(curve_grid)
    span_mesh, curve_mesh = np.meshgrid(span, curve, indexing="ij")
    left = np.stack((span_mesh, curve_mesh, np.zeros_like(span_mesh)), axis=-1)
    right = np.stack(
        (1.0 + span_mesh + seam_gap, curve_mesh, np.zeros_like(span_mesh)),
        axis=-1,
    )
    return AircraftGeometry(
        {
            "left": SurfacePatch(
                "left", "wing", SectionedSurface(span, curve, left)
            ),
            "right": SurfacePatch(
                "right", "wing", SectionedSurface(span, curve, right)
            ),
        },
        name="seam-test",
    )


def make_seams(reverse_b=False):
    return {
        "joint": PatchSeam(
            "joint",
            "left",
            "span_end",
            "right",
            "span_start",
            reverse_b=reverse_b,
        )
    }


def aircraft_from_points(reference, points):
    patches = {}
    for patch_id in reference.patch_ids:
        source = reference.patches[patch_id]
        patches[patch_id] = SurfacePatch(
            patch_id,
            source.role,
            SectionedSurface(
                source.surface.span_eta,
                source.surface.curve_eta,
                np.asarray(points[patch_id]),
            ),
            parent_id=source.parent_id,
        )
    return AircraftGeometry(patches, name="projected")


def test_seam_constrained_morph_closes_boundary_for_all_alpha_values():
    aircraft_a = make_aircraft(0.2)
    aircraft_b = make_aircraft(-0.1)
    seams = make_seams()

    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        points = seam_constrained_morph_points(
            aircraft_a, aircraft_b, seams, alpha
        )
        np.testing.assert_allclose(
            points["left"][-1, :, :],
            points["right"][0, :, :],
            rtol=0.0,
            atol=1.0e-14,
        )


def test_projection_reports_endpoint_correction_before_morphing():
    aircraft_a = make_aircraft(0.2)
    aircraft_b = make_aircraft(-0.1)
    seams = make_seams()

    correction_a = seam_constraint_correction_metrics(aircraft_a, seams)["joint"]
    correction_b = seam_constraint_correction_metrics(aircraft_b, seams)["joint"]

    assert correction_a.maximum_gap_before == pytest.approx(0.2)
    assert correction_a.maximum_point_correction == pytest.approx(0.1)
    assert correction_b.maximum_gap_before == pytest.approx(0.1)
    assert correction_b.maximum_point_correction == pytest.approx(0.05)


def test_closed_endpoints_are_preserved_by_seam_projection():
    aircraft = make_aircraft(0.0)
    points = {
        patch_id: aircraft.patches[patch_id].surface.points
        for patch_id in aircraft.patch_ids
    }
    constrained = constrain_aircraft_seams(points, aircraft, make_seams())
    for patch_id in aircraft.patch_ids:
        np.testing.assert_array_equal(constrained[patch_id], points[patch_id])


def test_seam_projection_does_not_mutate_input_arrays():
    aircraft = make_aircraft(0.2)
    points = {
        patch_id: np.array(aircraft.patches[patch_id].surface.points, copy=True)
        for patch_id in aircraft.patch_ids
    }
    before = {key: value.copy() for key, value in points.items()}
    constrain_aircraft_seams(points, aircraft, make_seams())
    for patch_id in points:
        np.testing.assert_array_equal(points[patch_id], before[patch_id])


def test_seam_projection_supports_reversed_boundary_parameterization():
    aircraft = make_aircraft(0.15)
    left = aircraft.patches["left"]
    right = aircraft.patches["right"]
    reversed_surface = SectionedSurface(
        right.surface.span_eta,
        right.surface.curve_eta,
        right.surface.points[:, ::-1, :],
    )
    reversed_aircraft = AircraftGeometry(
        {
            "left": left,
            "right": SurfacePatch("right", "wing", reversed_surface),
        }
    )
    points = {
        patch_id: reversed_aircraft.patches[patch_id].surface.points
        for patch_id in reversed_aircraft.patch_ids
    }
    constrained = constrain_aircraft_seams(
        points, reversed_aircraft, make_seams(reverse_b=True)
    )
    np.testing.assert_allclose(
        constrained["left"][-1],
        constrained["right"][0, ::-1, :],
    )


def test_seam_projection_requires_matching_boundary_parameter_grids():
    aircraft_a = make_aircraft(0.1)
    curve_b = np.linspace(0.0, 1.0, 4)
    span = np.linspace(0.0, 1.0, 3)
    span_mesh, curve_mesh = np.meshgrid(span, curve_b, indexing="ij")
    right_surface = SectionedSurface(
        span,
        curve_b,
        np.stack(
            (1.0 + span_mesh, curve_mesh, np.zeros_like(span_mesh)), axis=-1
        ),
    )
    aircraft = AircraftGeometry(
        {
            "left": aircraft_a.patches["left"],
            "right": SurfacePatch("right", "wing", right_surface),
        }
    )
    points = {
        patch_id: aircraft.patches[patch_id].surface.points
        for patch_id in aircraft.patch_ids
    }
    with pytest.raises(ValueError, match="matching edge parameter grids"):
        constrain_aircraft_seams(points, aircraft, make_seams())


def test_seam_projection_rejects_constraints_that_share_a_patch_corner():
    aircraft = make_aircraft(0.1)
    extra = SurfacePatch(
        "third",
        "wing",
        aircraft.patches["right"].surface,
    )
    three_patch = AircraftGeometry(
        {**dict(aircraft.patches), "third": extra}
    )
    seams = {
        "first": PatchSeam(
            "first", "left", "span_start", "right", "span_start"
        ),
        "second": PatchSeam(
            "second", "left", "curve_start", "third", "curve_start"
        ),
    }
    points = {
        patch_id: three_patch.patches[patch_id].surface.points
        for patch_id in three_patch.patch_ids
    }
    with pytest.raises(ValueError, match="shared boundary nodes"):
        constrain_aircraft_seams(points, three_patch, seams)


def test_projected_geometry_reports_closed_seam_after_morph():
    aircraft_a = make_aircraft(0.2)
    aircraft_b = make_aircraft(-0.1)
    seams = make_seams()
    points = seam_constrained_morph_points(aircraft_a, aircraft_b, seams, 0.4)
    projected = aircraft_from_points(aircraft_a, points)
    report = aircraft_seam_metrics(projected, seams)
    assert report["joint"].is_closed
    assert report["joint"].maximum_gap == pytest.approx(0.0, abs=1.0e-14)



def test_seam_residuals_and_nondimensional_penalty_have_expected_values():
    from cross_layout_morphing.geometry.constraints import (
        aircraft_seam_residuals,
        seam_constraint_penalty,
    )

    aircraft = make_aircraft(0.2)
    points = {
        patch_id: aircraft.patches[patch_id].surface.points
        for patch_id in aircraft.patch_ids
    }
    residuals = aircraft_seam_residuals(points, aircraft, make_seams())
    assert residuals["joint"].shape == (5, 3)
    np.testing.assert_allclose(residuals["joint"][:, 0], -0.2)
    np.testing.assert_allclose(residuals["joint"][:, 1:], 0.0)
    assert seam_constraint_penalty(
        points, aircraft, make_seams(), length_scale=1.0
    ) == pytest.approx(0.04)
    assert seam_constraint_penalty(
        points, aircraft, make_seams(), length_scale=2.0
    ) == pytest.approx(0.01)


def test_morphed_seam_penalty_tracks_intermediate_gap():
    from cross_layout_morphing.geometry.constraints import (
        morphed_aircraft_seam_penalty,
    )

    penalty = morphed_aircraft_seam_penalty(
        make_aircraft(0.2),
        make_aircraft(-0.1),
        make_seams(),
        0.5,
        length_scale=2.0,
    )
    assert penalty == pytest.approx(0.000625)


def test_seam_penalty_rejects_nonpositive_or_nonfinite_length_scale():
    from cross_layout_morphing.geometry.constraints import seam_constraint_penalty

    aircraft = make_aircraft(0.2)
    points = {
        patch_id: aircraft.patches[patch_id].surface.points
        for patch_id in aircraft.patch_ids
    }
    for value in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="length_scale"):
            seam_constraint_penalty(
                points, aircraft, make_seams(), length_scale=value
            )


def test_seam_residuals_allow_constraints_that_share_patch_corners():
    from cross_layout_morphing.geometry.constraints import aircraft_seam_residuals

    aircraft = make_aircraft(0.1)
    third = SurfacePatch("third", "wing", aircraft.patches["right"].surface)
    geometry = AircraftGeometry({**dict(aircraft.patches), "third": third})
    seams = {
        "first": PatchSeam(
            "first", "left", "span_start", "right", "span_start"
        ),
        "second": PatchSeam(
            "second", "left", "curve_start", "third", "curve_start"
        ),
    }
    points = {
        patch_id: geometry.patches[patch_id].surface.points
        for patch_id in geometry.patch_ids
    }
    residuals = aircraft_seam_residuals(points, geometry, seams)
    assert set(residuals) == {"first", "second"}



def test_projection_promotes_integer_point_arrays_before_midpoint_assignment():
    aircraft = make_aircraft(1.0)
    integer_points = {
        patch_id: np.rint(aircraft.patches[patch_id].surface.points).astype(int)
        for patch_id in aircraft.patch_ids
    }
    constrained = constrain_aircraft_seams(
        integer_points, aircraft, make_seams()
    )
    assert np.issubdtype(constrained["left"].dtype, np.floating)
    np.testing.assert_allclose(
        constrained["left"][-1],
        constrained["right"][0],
    )
    np.testing.assert_allclose(constrained["left"][-1, :, 0], 1.5)
