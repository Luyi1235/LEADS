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
