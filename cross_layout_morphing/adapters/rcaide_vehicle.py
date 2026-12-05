"""Import the aerodynamic surface patches of an RCAIDE Vehicle.

The result contains the native VLM camber-line patches for wings and the
simplified VLM lifting-plane patches for fuselages. It is not a full
outer-mold-line aircraft skin.
"""

from __future__ import annotations

from typing import Any

from ..geometry.aircraft import AircraftGeometry, SurfacePatch
from .rcaide_fuselage import rcaide_fuselage_to_sectioned_surfaces
from .rcaide_vlm import rcaide_wing_to_sectioned_surface


def _component_tag(component: Any, component_kind: str) -> str:
    tag = getattr(component, "tag", None)
    if not isinstance(tag, str) or not tag.strip():
        raise ValueError(f"Every imported {component_kind} must have a non-empty tag.")
    if tag != tag.strip():
        raise ValueError(f"{component_kind} tag must not contain surrounding whitespace.")
    return tag


def rcaide_vehicle_to_vlm_geometry(
    vehicle: Any,
    n_spanwise_panels: int,
    n_chordwise_panels: int,
    *,
    cosine_spacing: bool = True,
) -> AircraftGeometry:
    """Import all wing and fuselage VLM surfaces from an RCAIDE Vehicle.

    Wing patches are identified by component tag and side. Blended_Wing_Body
    components receive the distinct role "blended_wing_body"; conventional
    wings receive role "wing". Fuselage patches use role "fuselage_vlm_surface"
    to make their simplified lifting-plane representation explicit.

    This function creates a source-layout inventory. It does not infer
    correspondence between a conventional aircraft and a BWB, stitch patch
    boundaries, or construct full-thickness physical surfaces.
    """
    if isinstance(n_spanwise_panels, bool) or int(n_spanwise_panels) != n_spanwise_panels:
        raise ValueError("n_spanwise_panels must be a positive integer.")
    if isinstance(n_chordwise_panels, bool) or int(n_chordwise_panels) != n_chordwise_panels:
        raise ValueError("n_chordwise_panels must be a positive integer.")
    n_spanwise_panels = int(n_spanwise_panels)
    n_chordwise_panels = int(n_chordwise_panels)
    if n_spanwise_panels < 1 or n_chordwise_panels < 1:
        raise ValueError("VLM panel counts must be positive.")

    patches: dict[str, SurfacePatch] = {}
    vehicle_name = getattr(vehicle, "tag", "aircraft")

    for wing in getattr(vehicle, "wings", ()):
        tag = _component_tag(wing, "wing")
        wing_type = type(wing).__name__
        role = "blended_wing_body" if wing_type == "Blended_Wing_Body" else "wing"
        sides = ["positive"]
        if bool(getattr(wing, "xz_plane_symmetric", False)):
            sides.append("negative")

        for side in sides:
            patch_id = f"wing:{tag}:{side}"
            if patch_id in patches:
                raise ValueError(f"Duplicate VLM patch ID {patch_id!r}.")
            surface = rcaide_wing_to_sectioned_surface(
                wing,
                n_spanwise_panels,
                n_chordwise_panels,
                cosine_spacing=cosine_spacing,
                side=side,
            )
            patches[patch_id] = SurfacePatch(
                patch_id=patch_id,
                role=role,
                surface=surface,
            )

    for fuselage in getattr(vehicle, "fuselages", ()):
        tag = _component_tag(fuselage, "fuselage")
        surfaces = rcaide_fuselage_to_sectioned_surfaces(
            fuselage,
            n_spanwise_panels,
            n_chordwise_panels,
            cosine_spacing=cosine_spacing,
        )
        for side in ("positive", "negative"):
            patch_id = f"fuselage:{tag}:{side}"
            if patch_id in patches:
                raise ValueError(f"Duplicate VLM patch ID {patch_id!r}.")
            patches[patch_id] = SurfacePatch(
                patch_id=patch_id,
                role="fuselage_vlm_surface",
                surface=surfaces[side],
            )

    if not patches:
        raise ValueError(
            "The RCAIDE Vehicle contains no importable wing or fuselage VLM surfaces."
        )

    return AircraftGeometry(
        patches=patches,
        name=str(vehicle_name),
    )


def split_bwb_vlm_surface(
    wing: Any,
    surface: Any,
    *,
    name_prefix: str | None = None,
) -> dict[str, Any]:
    """Split one BWB half-wing VLM camber surface at the centerbody/wing break.

    The boundary is taken from the first segment that is not a
    Blended_Wing_Body_Fuselage_Segment. The returned patches are named
    centerbody and outer_wing and are reparameterized independently onto [0, 1].
    This is a VLM camber-line partition, not a physical outer-mold-line seam.

    If the segment-type transition cannot be identified, this function fails
    rather than guessing a centerbody boundary.
    """
    import numpy as np
    from ..geometry.sections import SectionedSurface, slice_sectioned_surface

    if not isinstance(surface, SectionedSurface):
        raise TypeError("surface must be a SectionedSurface.")
    segments = list(getattr(wing, "segments", {}).values())
    if len(segments) < 2:
        raise ValueError("BWB wing must contain at least two spanwise segments.")

    first_outer_segment = None
    for segment in segments[1:]:
        if type(segment).__name__ != "Blended_Wing_Body_Fuselage_Segment":
            first_outer_segment = segment
            break
    if first_outer_segment is None:
        raise ValueError("Could not identify the first ordinary outer-wing segment.")

    boundary = float(first_outer_segment.percent_span_location)
    if not np.isfinite(boundary) or not 0.0 < boundary < 1.0:
        raise ValueError("The BWB centerbody/outer-wing boundary must lie inside (0, 1).")

    prefix = name_prefix or getattr(wing, "tag", "bwb")
    return {
        "centerbody": slice_sectioned_surface(
            surface, 0.0, boundary, name=f"{prefix}_centerbody_vlm_camber"
        ),
        "outer_wing": slice_sectioned_surface(
            surface, boundary, 1.0, name=f"{prefix}_outer_wing_vlm_camber"
        ),
    }