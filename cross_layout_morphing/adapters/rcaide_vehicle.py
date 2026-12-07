"""Import the aerodynamic surface patches of an RCAIDE Vehicle.

The result contains the native VLM camber-line patches for wings and the
simplified VLM lifting-plane patches for fuselages. It is not a full
outer-mold-line aircraft skin.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..geometry.aircraft import AircraftGeometry, SurfacePatch
from ..geometry.sections import SectionedSurface, slice_sectioned_surface
from .rcaide_fuselage import rcaide_fuselage_to_sectioned_surfaces
from .rcaide_vlm import rcaide_wing_to_sectioned_surface


def _component_tag(component: Any, component_kind: str) -> str:
    tag = getattr(component, "tag", None)
    if not isinstance(tag, str) or not tag.strip():
        raise ValueError(f"Every imported {component_kind} must have a non-empty tag.")
    if tag != tag.strip():
        raise ValueError(f"{component_kind} tag must not contain surrounding whitespace.")
    return tag


def rcaide_vehicle_vlm_patch_order(vehicle: Any) -> tuple[str, ...]:
    """Return patch IDs in RCAIDE's native wing-then-fuselage assembly order."""
    order: list[str] = []
    for wing in getattr(vehicle, "wings", ()):
        tag = _component_tag(wing, "wing")
        sides = ("positive", "negative") if bool(
            getattr(wing, "xz_plane_symmetric", False)
        ) else ("positive",)
        order.extend(f"wing:{tag}:{side}" for side in sides)
    for fuselage in getattr(vehicle, "fuselages", ()):
        tag = _component_tag(fuselage, "fuselage")
        order.extend(
            f"fuselage:{tag}:{side}"
            for side in ("positive", "negative")
        )
    if not order:
        raise ValueError("The RCAIDE vehicle contains no VLM lifting surfaces.")
    if len(set(order)) != len(order):
        raise ValueError("The RCAIDE vehicle contains duplicate VLM component tags.")
    return tuple(order)


def rcaide_vehicle_to_vlm_geometry(
    vehicle: Any,
    n_spanwise_panels: int,
    n_chordwise_panels: int,
    *,
    cosine_spacing: bool = True,
    split_bwb_vlm_surfaces: bool = False,
    bwb_body_cutoff_segment_tag: str | None = None,
) -> AircraftGeometry:
    """Import all wing and fuselage VLM surfaces from an RCAIDE Vehicle.

    Wing patches are identified by component tag and side. Horizontal and
    vertical tails receive distinct roles so the VLM adapter can preserve
    native tail flags. Blended_Wing_Body components receive the distinct role
    "blended_wing_body"; conventional wings receive role "wing". Fuselage
    patches use role "fuselage_vlm_surface"
    to make their simplified lifting-plane representation explicit.

    This function creates a source-layout inventory. When
    split_bwb_vlm_surfaces is true, each BWB VLM camber patch is split at the
    requested segment into separate centerbody and outer-wing patches.
    Otherwise it does not infer correspondence between layouts, stitch patch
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

    if not isinstance(split_bwb_vlm_surfaces, bool):
        raise TypeError("split_bwb_vlm_surfaces must be a boolean.")
    if bwb_body_cutoff_segment_tag is not None:
        if not isinstance(bwb_body_cutoff_segment_tag, str) or not bwb_body_cutoff_segment_tag.strip():
            raise ValueError("bwb_body_cutoff_segment_tag must be None or a non-empty string.")

    patches: dict[str, SurfacePatch] = {}
    vehicle_name = getattr(vehicle, "tag", "aircraft")
    split_bwb_count = 0

    for wing in getattr(vehicle, "wings", ()):
        tag = _component_tag(wing, "wing")
        wing_type = type(wing).__name__
        if wing_type == "Horizontal_Tail":
            role = "horizontal_tail"
        elif wing_type == "Vertical_Tail":
            role = "vertical_tail"
        elif wing_type == "Blended_Wing_Body":
            role = "blended_wing_body"
        elif bool(getattr(wing, "vertical", False)):
            role = "vertical_wing"
        else:
            role = "wing"
        symmetric = bool(getattr(wing, "xz_plane_symmetric", False))
        vortex_lift = bool(getattr(wing, "vortex_lift", False))
        sides = ["positive"]
        if symmetric:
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
            if split_bwb_vlm_surfaces and role == "blended_wing_body":
                split_surfaces = split_bwb_vlm_surface(
                    wing,
                    surface,
                    cutoff_segment_tag=bwb_body_cutoff_segment_tag,
                    name_prefix=tag,
                )
                split_bwb_count += 1
                for region, region_surface in split_surfaces.items():
                    split_patch_id = f"bwb_{region}:{tag}:{side}"
                    if split_patch_id in patches:
                        raise ValueError(f"Duplicate VLM patch ID {split_patch_id!r}.")
                    patches[split_patch_id] = SurfacePatch(
                        patch_id=split_patch_id,
                        role="centerbody" if region == "centerbody" else "wing",
                        surface=region_surface,
                        component_id=f"bwb_{region}:{tag}",
                        side=side,
                        symmetric=symmetric,
                        vortex_lift=vortex_lift,
                    )
            else:
                patches[patch_id] = SurfacePatch(
                    patch_id=patch_id,
                    role=role,
                    surface=surface,
                    component_id=f"wing:{tag}",
                    side=side,
                    symmetric=symmetric,
                    vortex_lift=vortex_lift,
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
                component_id=f"fuselage:{tag}",
                side=side,
                symmetric=True,
                vortex_lift=False,
            )

    if split_bwb_vlm_surfaces and split_bwb_count == 0:
        raise ValueError("split_bwb_vlm_surfaces was requested but no Blended_Wing_Body component was found.")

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
    cutoff_segment_tag: str | None = None,
    name_prefix: str | None = None,
) -> dict[str, SectionedSurface]:
    """Split one BWB half-wing VLM camber surface at a selected segment.

    If cutoff_segment_tag is supplied, the matching segment's native
    percent_span_location defines the boundary. This is the preferred mode
    for reproducible reference cases (for example, Cabin_Wall versus
    Fuel_Wall). If omitted, the first segment that is not a
    Blended_Wing_Body_Fuselage_Segment is used as a structural fallback.

    The result contains centerbody and outer_wing patches, each reparameterized
    independently onto [0, 1]. This is a VLM camber-line partition, not a
    physical outer-mold-line seam.
    """
    if not isinstance(surface, SectionedSurface):
        raise TypeError("surface must be a SectionedSurface.")

    segments = list(getattr(wing, "segments", {}).values())
    if len(segments) < 2:
        raise ValueError("BWB wing must contain at least two spanwise segments.")

    if cutoff_segment_tag is not None:
        normalize_tag = lambda value: "".join(
            character.lower() for character in str(value) if character.isalnum()
        )
        requested_tag = normalize_tag(cutoff_segment_tag)
        matches = [
            segment
            for segment in segments
            if normalize_tag(getattr(segment, "tag", "")) == requested_tag
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one BWB segment tagged {cutoff_segment_tag!r}; "
                f"found {len(matches)}."
            )
        boundary_segment = matches[0]
    else:
        boundary_segment = next(
            (
                segment
                for segment in segments[1:]
                if type(segment).__name__ != "Blended_Wing_Body_Fuselage_Segment"
            ),
            None,
        )
        if boundary_segment is None:
            raise ValueError(
                "Could not identify the first ordinary outer-wing segment."
            )

    boundary = float(boundary_segment.percent_span_location)
    if not np.isfinite(boundary) or not 0.0 < boundary < 1.0:
        raise ValueError(
            "The BWB centerbody/outer-wing boundary must lie strictly inside (0, 1)."
        )

    prefix = name_prefix or getattr(wing, "tag", "bwb")
    return {
        "centerbody": slice_sectioned_surface(
            surface,
            0.0,
            boundary,
            name=f"{prefix}_centerbody_vlm_camber",
        ),
        "outer_wing": slice_sectioned_surface(
            surface,
            boundary,
            1.0,
            name=f"{prefix}_outer_wing_vlm_camber",
        ),
    }
