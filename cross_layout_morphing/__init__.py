"""Cross-layout section morphing tools for RCAIDE."""

from .rcaide_adapter import from_rcaide_wing
from .rcaide_mission import (
    attach_section_layouts_to_vlm_analysis,
    evaluate_section_morphed_vlm_analysis,
)
from .section_lattice import (
    generate_vortex_distribution_from_sections,
    inject_section_layouts_into_vortex_distribution,
    section_lattice_fields,
    section_mesh_fields,
    section_reference_values,
    validate_section_layout_for_vlm,
)
from .sections import (
    SectionLayout,
    assert_compatible_grids,
    assert_geometry_valid,
    blend_layouts,
    geometry_validity,
    make_section_layout,
    resample_layout,
    surface_mesh,
)

__all__ = [
    "SectionLayout",
    "assert_compatible_grids",
    "assert_geometry_valid",
    "blend_layouts",
    "from_rcaide_wing",
    "attach_section_layouts_to_vlm_analysis",
    "evaluate_section_morphed_vlm_analysis",
    "generate_vortex_distribution_from_sections",
    "inject_section_layouts_into_vortex_distribution",
    "section_lattice_fields",
    "section_mesh_fields",
    "section_reference_values",
    "validate_section_layout_for_vlm",
    "geometry_validity",
    "make_section_layout",
    "resample_layout",
    "surface_mesh",
]
