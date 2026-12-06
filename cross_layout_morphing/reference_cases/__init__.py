"""Reference aircraft-pair setup helpers."""

from .boeing_737_to_bwb import (
    ReferencePairMetadata,
    build_737_bwb_reference_pair,
    build_737_bwb_patch_seams,
    derive_737_bwb_span_cutoffs,
)

__all__ = [
    "ReferencePairMetadata",
    "build_737_bwb_reference_pair",
    "build_737_bwb_patch_seams",
    "derive_737_bwb_span_cutoffs",
]
