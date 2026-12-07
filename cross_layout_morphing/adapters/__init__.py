"""Adapters between project geometry and external analysis tools."""

from .rcaide_fuselage import rcaide_fuselage_to_sectioned_surfaces
from .rcaide_vehicle import (
    rcaide_vehicle_to_vlm_geometry,
    rcaide_vehicle_vlm_patch_order,
    split_bwb_vlm_surface,
)
from .rcaide_vlm import rcaide_wing_to_sectioned_surface
from .rcaide_vlm_objective import (
    NativeRCAIDEVLMObjective,
    make_native_rcaide_vlm_objective,
)
from .sectioned_vlm import (
    RCAIDE_VLM_LATTICE_FIELDS,
    VLMDistribution,
    sectioned_aircraft_to_vlm_distribution,
)
from .rcaide_vlm_validation import (
    VLMNodeParityReport,
    compare_vlm_node_arrays,
    validate_rcaide_wing_vlm_nodes,
)

__all__ = [
    "NativeRCAIDEVLMObjective",
    "RCAIDE_VLM_LATTICE_FIELDS",
    "VLMDistribution",
    "VLMNodeParityReport",
    "compare_vlm_node_arrays",
    "rcaide_fuselage_to_sectioned_surfaces",
    "rcaide_vehicle_to_vlm_geometry",
    "rcaide_vehicle_vlm_patch_order",
    "split_bwb_vlm_surface",
    "rcaide_wing_to_sectioned_surface",
    "sectioned_aircraft_to_vlm_distribution",
    "validate_rcaide_wing_vlm_nodes",
    "make_native_rcaide_vlm_objective",
]
