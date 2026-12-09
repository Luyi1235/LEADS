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

from .control_surface_transition import (
    ControlSurfaceMorphBasis,
    build_737_bwb_elevator_morph_basis,
)
from .whole_vehicle_transition import (
    whole_vehicle_vlm_patch_order,
    WholeVehicleTransition, align_737_bwb_whole_vehicle,
    build_737_bwb_whole_vehicle_transition,
)
from .mission_transition import build_planform_transition_vehicle

__all__ = [
    "ControlSurfaceMorphBasis",
    "build_737_bwb_elevator_morph_basis",
    "whole_vehicle_vlm_patch_order",
    "WholeVehicleTransition",
    "align_737_bwb_whole_vehicle",
    "build_737_bwb_whole_vehicle_transition",
    "build_planform_transition_vehicle",
    "BwbCutoffCandidate",
    "ReferencePairMetadata",
    "build_737_bwb_reference_pair",
    "build_737_bwb_seam_map",
    "build_737_bwb_seam_scales",
    "list_bwb_cutoff_candidates",
    "derive_737_bwb_span_cutoffs",
]
