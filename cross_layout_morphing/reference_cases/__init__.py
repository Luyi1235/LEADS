"""Reference aircraft-pair setup helpers."""

from .boeing_737_to_bwb import (
    BwbCutoffCandidate,
    list_bwb_cutoff_candidates,
    ReferencePairMetadata,
    build_737_bwb_reference_pair,
    build_737_bwb_seam_map,
    build_737_bwb_seam_scales,
    derive_737_bwb_span_cutoffs,
)

from .whole_vehicle_transition import (
    WholeVehicleTransition, align_737_bwb_whole_vehicle,
    build_737_bwb_whole_vehicle_transition,
)

__all__ = [
    "WholeVehicleTransition",
    "align_737_bwb_whole_vehicle",
    "build_737_bwb_whole_vehicle_transition",
    "BwbCutoffCandidate",
    "ReferencePairMetadata",
    "build_737_bwb_reference_pair",
    "build_737_bwb_seam_map",
    "build_737_bwb_seam_scales",
    "list_bwb_cutoff_candidates",
    "derive_737_bwb_span_cutoffs",
]
