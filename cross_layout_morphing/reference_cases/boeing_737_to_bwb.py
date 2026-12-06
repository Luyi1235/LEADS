"""Provisional reference correspondence for RCAIDE's 737 and BWB examples.

The cut locations are derived from vehicle component metadata, and the
resulting patch pairing remains a geometric/aerodynamic hypothesis. Declared
camber-sheet seams have positional closure and triangle-intersection screens;
C1 smoothness, full-thickness OML validity and aerodynamic equivalence are
not established.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import string

import numpy as np
from typing import Any

from ..adapters.rcaide_vehicle import rcaide_vehicle_to_vlm_geometry
from ..geometry.aircraft import AircraftGeometry
from ..geometry.quality import PatchSeam
from ..geometry.correspondence import (
    PatchCorrespondence,
    PatchSource,
    build_corresponding_aircraft_pair,
)


_TAG_CHARS = string.punctuation + string.whitespace
_TAG_TRANSLATION = str.maketrans(
    _TAG_CHARS + string.ascii_uppercase,
    "_" * len(_TAG_CHARS) + string.ascii_lowercase,
)


@dataclass(frozen=True)
class BwbCutoffCandidate:
    """One valid interior BWB wing-segment boundary candidate."""

    segment_tag: str
    eta: float

    def __post_init__(self) -> None:
        if not isinstance(self.segment_tag, str) or not self.segment_tag.strip():
            raise ValueError("segment_tag must be a non-empty string.")
        value = float(self.eta)
        if not np.isfinite(value) or not 0.0 < value < 1.0:
            raise ValueError("eta must be finite and lie in (0, 1).")
        object.__setattr__(self, "eta", value)


@dataclass(frozen=True)
class ReferencePairMetadata:
    """Derived cut locations and source component tags for the reference pair."""

    vehicle_737_tag: str
    vehicle_bwb_tag: str
    fuselage_737_tag: str
    wing_737_tag: str
    wing_bwb_tag: str
    bwb_body_cutoff_segment_tag: str
    eta_737_wing_cutoff: float
    eta_bwb_body_cutoff: float
    n_span_centerbody: int
    n_span_outer_wing: int
    n_curve: int


def _normalize_tag(tag: str) -> str:
    if not isinstance(tag, str) or not tag.strip():
        raise ValueError("Component tags must be non-empty strings.")
    return tag.translate(_TAG_TRANSLATION)


def _iter_components(container: Any) -> Any:
    return container.values() if isinstance(container, Mapping) else container


def _find_component(container: Any, tag: str, component_kind: str) -> Any:
    normalized_tag = _normalize_tag(tag)
    matches = [
        component
        for component in _iter_components(container)
        if _normalize_tag(getattr(component, "tag", "")) == normalized_tag
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one {component_kind} tagged {normalized_tag!r}; "
            f"found {len(matches)}."
        )
    return matches[0]


def derive_737_bwb_span_cutoffs(
    fuselage_737: Any,
    wing_737: Any,
    wing_bwb: Any,
    *,
    bwb_body_cutoff_segment_tag: str = "Cabin_Wall",
) -> tuple[float, float]:
    """Derive provisional normalized span cuts from the reference components.

    The 737 cut is fuselage half-width divided by the 737 wing semi-span.
    The BWB cut is the selected segment's native percent_span_location.
    Both values are normalized to the positive half-span.
    """
    if not bool(getattr(wing_737, "xz_plane_symmetric", False)):
        raise ValueError("The 737 main wing must be xz-plane symmetric.")
    if not bool(getattr(wing_bwb, "xz_plane_symmetric", False)):
        raise ValueError("The BWB main wing must be xz-plane symmetric.")

    fuselage_width = float(fuselage_737.width)
    wing_737_projected_span = float(wing_737.spans.projected)
    if (
        not fuselage_width > 0.0
        or not wing_737_projected_span > 0.0
    ):
        raise ValueError("737 fuselage width and wing projected span must be positive.")

    wing_737_semi_span = 0.5 * wing_737_projected_span
    eta_737 = (0.5 * fuselage_width) / wing_737_semi_span

    segment = _find_component(
        wing_bwb.segments,
        bwb_body_cutoff_segment_tag,
        "BWB wing segment",
    )
    eta_bwb = float(segment.percent_span_location)

    if not 0.0 < eta_737 < 1.0:
        raise ValueError(
            f"Derived 737 wing cut {eta_737:.6g} is outside (0, 1)."
        )
    if not 0.0 < eta_bwb < 1.0:
        raise ValueError(
            f"Derived BWB body cut {eta_bwb:.6g} is outside (0, 1)."
        )
    return eta_737, eta_bwb


def build_737_bwb_reference_pair(
    vehicle_737: Any,
    vehicle_bwb: Any,
    *,
    wing_737_tag: str = "main_wing",
    fuselage_737_tag: str = "fuselage",
    wing_bwb_tag: str = "main_wing",
    bwb_body_cutoff_segment_tag: str = "Cabin_Wall",
    n_source_spanwise_panels: int = 48,
    n_source_chordwise_panels: int = 12,
    n_span_centerbody: int = 16,
    n_span_outer_wing: int = 24,
    n_curve: int = 13,
    cosine_spacing: bool = True,
) -> tuple[AircraftGeometry, AircraftGeometry, ReferencePairMetadata]:
    """Build aligned, provisional VLM patch sets for the reference 737 and BWB.

    The 737 main-wing region inboard of the fuselage half-width is paired with
    the BWB inboard Blended_Wing_Body region up to the selected BWB segment.
    The 737 main-wing region outboard of the fuselage half-width is paired
    with the BWB wing outboard of that segment. The separate 737 fuselage VLM
    lifting plane is excluded from this wing-surface morph correspondence.

    This first-pass mapping excludes horizontal/vertical tails from the
    canonical morph set. Declared camber-sheet seams can be checked for
    positional closure, C1 tangent compatibility and triangle intersections,
    but full-thickness OML validity and aerodynamic equivalence remain open.
    """
    wing_737_tag = _normalize_tag(wing_737_tag)
    fuselage_737_tag = _normalize_tag(fuselage_737_tag)
    wing_bwb_tag = _normalize_tag(wing_bwb_tag)
    bwb_body_cutoff_segment_tag = _normalize_tag(bwb_body_cutoff_segment_tag)

    wing_737 = _find_component(vehicle_737.wings, wing_737_tag, "737 wing")
    fuselage_737 = _find_component(
        vehicle_737.fuselages,
        fuselage_737_tag,
        "737 fuselage",
    )
    wing_bwb = _find_component(vehicle_bwb.wings, wing_bwb_tag, "BWB wing")

    eta_737, eta_bwb = derive_737_bwb_span_cutoffs(
        fuselage_737,
        wing_737,
        wing_bwb,
        bwb_body_cutoff_segment_tag=bwb_body_cutoff_segment_tag,
    )

    geometry_737 = rcaide_vehicle_to_vlm_geometry(
        vehicle_737,
        n_source_spanwise_panels,
        n_source_chordwise_panels,
        cosine_spacing=cosine_spacing,
    )
    geometry_bwb = rcaide_vehicle_to_vlm_geometry(
        vehicle_bwb,
        n_source_spanwise_panels,
        n_source_chordwise_panels,
        cosine_spacing=cosine_spacing,
        split_bwb_vlm_surfaces=True,
        bwb_body_cutoff_segment_tag=bwb_body_cutoff_segment_tag,
    )

    correspondences: dict[str, PatchCorrespondence] = {}
    for side in ("positive", "negative"):
        body_patch_id = f"centerbody:{side}"
        outer_patch_id = f"outer_wing:{side}"

        correspondences[body_patch_id] = PatchCorrespondence(
            patch_id=body_patch_id,
            role="centerbody",
            source_a=PatchSource(
                f"wing:{wing_737_tag}:{side}",
                span_interval=(0.0, eta_737),
            ),
            source_b=PatchSource(
                f"bwb_centerbody:{wing_bwb_tag}:{side}",
            ),
            n_span=n_span_centerbody,
            n_curve=n_curve,
        )
        correspondences[outer_patch_id] = PatchCorrespondence(
            patch_id=outer_patch_id,
            role="wing",
            source_a=PatchSource(
                f"wing:{wing_737_tag}:{side}",
                span_interval=(eta_737, 1.0),
            ),
            source_b=PatchSource(
                f"bwb_outer_wing:{wing_bwb_tag}:{side}",
            ),
            n_span=n_span_outer_wing,
            n_curve=n_curve,
        )

    aligned_737, aligned_bwb = build_corresponding_aircraft_pair(
        geometry_737,
        geometry_bwb,
        correspondences,
    )
    metadata = ReferencePairMetadata(
        vehicle_737_tag=str(getattr(vehicle_737, "tag", "737")),
        vehicle_bwb_tag=str(getattr(vehicle_bwb, "tag", "BWB")),
        fuselage_737_tag=fuselage_737_tag,
        wing_737_tag=wing_737_tag,
        wing_bwb_tag=wing_bwb_tag,
        bwb_body_cutoff_segment_tag=bwb_body_cutoff_segment_tag,
        eta_737_wing_cutoff=eta_737,
        eta_bwb_body_cutoff=eta_bwb,
        n_span_centerbody=n_span_centerbody,
        n_span_outer_wing=n_span_outer_wing,
        n_curve=n_curve,
    )
    return aligned_737, aligned_bwb, metadata

def build_737_bwb_seam_map(
    metadata: ReferencePairMetadata,
    *,
    layout: str,
    alpha: float | None = None,
) -> dict[str, PatchSeam]:
    """Build scale-aware centerbody/outer-wing seams for one reference state.

    layout may be "737", "BWB", or "morph". For an intermediate morph,
    alpha linearly interpolates the two normalized cut locations. The
    transverse scales convert each patch's local [0, 1] span coordinate into
    the common full-wing normalized span coordinate: 1/eta on the inboard
    patch and 1/(1-eta) on the outboard patch.
    """
    if not isinstance(metadata, ReferencePairMetadata):
        raise TypeError("metadata must be a ReferencePairMetadata.")
    if layout == "737":
        cutoff = metadata.eta_737_wing_cutoff
    elif layout == "BWB":
        cutoff = metadata.eta_bwb_body_cutoff
    elif layout == "morph":
        if alpha is None:
            raise ValueError("alpha is required when layout='morph'.")
        value = float(alpha)
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("alpha must be finite and lie in [0, 1].")
        cutoff = (
            (1.0 - value) * metadata.eta_737_wing_cutoff
            + value * metadata.eta_bwb_body_cutoff
        )
    else:
        raise ValueError("layout must be '737', 'BWB', or 'morph'.")
    if not 0.0 < cutoff < 1.0:
        raise ValueError("The selected normalized seam cutoff must lie in (0, 1).")

    seams = {
        f"centerbody_outer_wing_{side}": PatchSeam(
            seam_id=f"centerbody_outer_wing_{side}",
            patch_a=f"centerbody:{side}",
            edge_a="span_end",
            patch_b=f"outer_wing:{side}",
            edge_b="span_start",
            transverse_scale_a=1.0 / cutoff,
            transverse_scale_b=1.0 / (1.0 - cutoff),
        )
        for side in ("positive", "negative")
    }
    # The two half-centerbody camber sheets meet along the aircraft symmetry
    # plane. This is a positional/topological join, not a required C1 join:
    # the fuselage/wing-root region may contain a physical crease.
    seams["centerbody_symmetry"] = PatchSeam(
        seam_id="centerbody_symmetry",
        patch_a="centerbody:positive",
        edge_a="span_start",
        patch_b="centerbody:negative",
        edge_b="span_start",
        c1_required=False,
    )
    return seams




def build_737_bwb_seam_scales(
    metadata: ReferencePairMetadata,
    alpha: Any,
    *,
    xp: Any | None = None,
) -> dict[str, tuple[Any, Any]]:
    """Return alpha-dependent C1 transverse scales in NumPy or JAX.

    The local span derivatives of the centerbody and outer-wing patches are
    converted to the same normalized full-wing span coordinate. Unlike
    build_737_bwb_seam_map, this function does not convert alpha to a Python
    float and can therefore be called inside a JAX objective.
    """
    if not isinstance(metadata, ReferencePairMetadata):
        raise TypeError("metadata must be a ReferencePairMetadata.")
    if xp is None:
        xp = np
    value = xp.asarray(alpha)
    if xp is np:
        scalar = float(value)
        if not np.isfinite(scalar) or not 0.0 <= scalar <= 1.0:
            raise ValueError("alpha must be finite and lie in [0, 1].")
    cutoff = (
        (1.0 - value) * metadata.eta_737_wing_cutoff
        + value * metadata.eta_bwb_body_cutoff
    )
    return {
        f"centerbody_outer_wing_{side}": (
            1.0 / cutoff,
            1.0 / (1.0 - cutoff),
        )
        for side in ("positive", "negative")
    }


def list_bwb_cutoff_candidates(
    vehicle_bwb: Any,
    *,
    wing_bwb_tag: str = "main_wing",
) -> tuple[BwbCutoffCandidate, ...]:
    """List interior BWB segment boundaries suitable for a centerbody cut.

    Candidates are returned in increasing normalized span order. Segments at
    eta=0 or eta=1 are excluded because they cannot divide the wing into two
    non-empty patches.
    """
    wing = _find_component(
        vehicle_bwb.wings,
        wing_bwb_tag,
        "BWB wing",
    )
    candidates: list[BwbCutoffCandidate] = []
    for segment in _iter_components(wing.segments):
        tag = getattr(segment, "tag", None)
        eta_value = getattr(segment, "percent_span_location", None)
        if tag is None or eta_value is None:
            continue
        eta = float(eta_value)
        if np.isfinite(eta) and 0.0 < eta < 1.0:
            candidates.append(
                BwbCutoffCandidate(
                    segment_tag=_normalize_tag(str(tag)),
                    eta=eta,
                )
            )
    if not candidates:
        raise ValueError(
            f"BWB wing {wing_bwb_tag!r} has no interior segment cut candidates."
        )
    tags = [item.segment_tag for item in candidates]
    if len(tags) != len(set(tags)):
        raise ValueError("BWB wing contains duplicate normalized segment tags.")
    return tuple(sorted(candidates, key=lambda item: item.eta))
