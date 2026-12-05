"""Geometry representations and morphing kernels."""

from .aircraft import (
    AircraftGeometry,
    SurfacePatch,
    assert_compatible_aircraft_geometries,
    morph_aircraft_points,
    resample_aircraft_geometry,
)
from .sections import (
    SectionedSurface,
    assert_compatible_surfaces,
    morph_section_points,
    morph_surfaces,
    resample_sectioned_surface,
    uniform_parameter_grid,
    validate_morph_parameter,
)

__all__ = [
    "AircraftGeometry",
    "SectionedSurface",
    "SurfacePatch",
    "assert_compatible_aircraft_geometries",
    "assert_compatible_surfaces",
    "morph_aircraft_points",
    "morph_section_points",
    "morph_surfaces",
    "resample_aircraft_geometry",
    "resample_sectioned_surface",
    "uniform_parameter_grid",
    "validate_morph_parameter",
]
