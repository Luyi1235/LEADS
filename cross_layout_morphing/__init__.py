"""Cross-layout morphing tools developed on top of RCAIDE."""

from .geometry.aircraft import (
    AircraftGeometry,
    SurfacePatch,
    assert_compatible_aircraft_geometries,
    morph_aircraft_points,
    resample_aircraft_geometry,
)
from .geometry.correspondence import (
    PatchCorrespondence,
    PatchSource,
    build_corresponding_aircraft_pair,
)
from .geometry.quality import (
    SurfaceQualityMetrics,
    aircraft_quality_metrics,
    assert_aircraft_quality,
    assert_surface_quality,
    surface_quality_metrics,
)
from .geometry.sections import (
    SectionedSurface,
    assert_compatible_surfaces,
    morph_section_points,
    morph_surfaces,
    partition_sectioned_surface,
    resample_sectioned_surface,
    slice_sectioned_surface,
    uniform_parameter_grid,
    validate_morph_parameter,
)

__all__ = [
    "AircraftGeometry",
    "PatchCorrespondence",
    "PatchSeam",
    "PatchSource",
    "SectionedSurface",
    "SurfacePatch",
    "SeamQualityMetrics",
    "SurfaceQualityMetrics",
    "aircraft_quality_metrics",
    "aircraft_seam_metrics",
    "assert_aircraft_quality",
    "assert_aircraft_seams_closed",
    "assert_compatible_aircraft_geometries",
    "assert_compatible_surfaces",
    "assert_surface_quality",
    "build_corresponding_aircraft_pair",
    "compare_patch_seam",
    "morph_aircraft_points",
    "morphed_aircraft_quality_metrics",
    "morphed_aircraft_seam_metrics",
    "morph_section_points",
    "morph_surfaces",
    "partition_sectioned_surface",
    "resample_aircraft_geometry",
    "resample_sectioned_surface",
    "slice_sectioned_surface",
    "surface_quality_metrics",
    "uniform_parameter_grid",
    "validate_morph_parameter",
]
