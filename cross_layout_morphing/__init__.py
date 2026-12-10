"""Fixed-topology section-based cross-layout morphing."""
from .representation import SectionLayout, canonicalize_wing, blend_layouts, evaluate_reference_surface
from .validation import validate_layout, validate_blend
__all__ = ["SectionLayout", "canonicalize_wing", "blend_layouts", "evaluate_reference_surface", "validate_layout", "validate_blend"]
