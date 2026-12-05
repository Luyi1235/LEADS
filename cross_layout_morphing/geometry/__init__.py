"""Geometry representations and morphing kernels."""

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
    "SectionedSurface",
    "assert_compatible_surfaces",
    "morph_section_points",
    "morph_surfaces",
    "resample_sectioned_surface",
    "uniform_parameter_grid",
    "validate_morph_parameter",
]
