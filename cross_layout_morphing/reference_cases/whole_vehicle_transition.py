"""Whole-vehicle 737/BWB topology relaxation with reversible native endpoints.

This is a geometry/participation model, not an activation-aware VLM solver.
The main wing uses unsplit native grids to preserve endpoint discretization.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from ..adapters.rcaide_vehicle import rcaide_vehicle_to_vlm_geometry
from ..geometry.appendage_mapping import SplitMergeSurfaceCorrespondence
from ..geometry.aircraft import AircraftGeometry, SurfacePatch
from ..geometry.sections import SectionedSurface, assert_compatible_surfaces
from ..geometry.topology import (
    PatchLifecycle, TopologyTransition, TopologyMorphState,
    assert_topology_transition_compatible, topology_aware_morph_aircraft_points,
)


@dataclass(frozen=True)
class WholeVehicleTransition:
    """Canonical endpoints and original patch IDs/metadata for native recovery."""

    source: AircraftGeometry
    target: AircraftGeometry
    transition: TopologyTransition
    native_source: AircraftGeometry
    native_target: AircraftGeometry
    source_ids: Mapping[str, str]
    target_ids: Mapping[str, str]
    appendage_correspondences: Mapping[str, SplitMergeSurfaceCorrespondence] | None = None

    def __post_init__(self):
        assert_topology_transition_compatible(self.source, self.target, self.transition)
        for field, native, endpoint in (
            ("source_ids", self.native_source, "source_weight"),
            ("target_ids", self.native_target, "target_weight"),
        ):
            ids = dict(getattr(self, field))
            active = {key for key, life in self.transition.lifecycles.items()
                      if getattr(life, endpoint) == 1.0}
            if (set(ids) != active or len(set(ids.values())) != len(ids)
                    or set(ids.values()) != set(native.patch_ids)):
                raise ValueError("Endpoint mapping must cover each native patch exactly once.")
            object.__setattr__(self, field, MappingProxyType(ids))

        correspondences = dict(self.appendage_correspondences or {})
        for source_id, correspondence in correspondences.items():
            if not isinstance(correspondence, SplitMergeSurfaceCorrespondence):
                raise TypeError("appendage_correspondences values must be SplitMergeSurfaceCorrespondence objects.")
            if source_id != correspondence.source_patch_id:
                raise ValueError("Appendage correspondence key must match its source patch ID.")
            if source_id not in self.transition.patch_ids or any(
                target_id not in self.transition.patch_ids
                for target_id in correspondence.target_patch_ids
            ):
                raise ValueError("Appendage correspondence references a patch outside the canonical inventory.")
        object.__setattr__(self, "appendage_correspondences", MappingProxyType(correspondences))

    def evaluate(self, alpha: Any, *, xp: Any = None) -> TopologyMorphState:
        return topology_aware_morph_aircraft_points(
            self.source, self.target, alpha, self.transition, xp=xp
        )

    def native_endpoint(self, layout: str) -> AircraftGeometry:
        """Host-only: recover active geometry and original native component metadata.

        Do not use this discrete operation for intermediate alpha or JAX traces.
        Inactive proxies are omitted, not handed to an unweighted VLM.
        """
        if layout == "737":
            alpha, native, ids = 0.0, self.native_source, self.source_ids
        elif layout == "BWB":
            alpha, native, ids = 1.0, self.native_target, self.target_ids
        else:
            raise ValueError("layout must be '737' or 'BWB'.")
        state = self.evaluate(alpha)
        patches = {}
        for canonical, native_id in ids.items():
            original = native.patches[native_id]
            grid = original.surface
            surface = SectionedSurface(
                grid.span_eta, grid.curve_eta, state.points[canonical], grid.name
            )
            patches[native_id] = replace(original, surface=surface)
        return AircraftGeometry(patches, name=native.name)


def _select(geometry, role, sides, component_id=None):
    patches = [p for p in geometry.patches.values()
               if p.role == role and (component_id is None or p.component_id == component_id)]
    if (len(patches) != len(sides) or {p.side for p in patches} != set(sides)
            or len({p.component_id for p in patches}) != 1):
        raise ValueError(f"{geometry.name}: expected one {role} component with sides {sides}.")
    if any(p.parent_id is not None for p in patches):
        raise ValueError("Reference inventory must contain independent native patches.")
    if any(p.symmetric != (len(sides) == 2) for p in patches):
        raise ValueError(f"{geometry.name}: unexpected {role} symmetry.")
    return {p.side: p for p in patches}


def align_737_bwb_whole_vehicle(
    native_737: AircraftGeometry,
    native_bwb: AircraftGeometry,
    *,
    wing_737_id: str = "wing:main_wing",
    wing_bwb_id: str = "wing:main_wing",
) -> WholeVehicleTransition:
    """Align the pinned reference inventory with an explicit vertical-tail split.

    The 737 central fin is mapped into each BWB twin-fin root frame to form
    source continuation proxies. The two target fins are mapped back into the
    central-fin frame and blended to form its target continuation proxy.
    Horizontal-tail and fuselage-plane birth/death still use noncollapsed
    endpoint proxies; lifecycle weights, not coordinate collapse, represent
    their participation. This is a geometric correspondence, not a structural
    load path or a claim of physical attachment. Shared main-wing grids must
    already match; no silent main-wing resampling is allowed.
    """
    sides = ("positive", "negative")
    wa = _select(native_737, "wing", sides, wing_737_id)
    wb = _select(native_bwb, "blended_wing_body", sides, wing_bwb_id)
    ha = _select(native_737, "horizontal_tail", sides)
    va = _select(native_737, "vertical_tail", ("positive",))
    vb = _select(native_bwb, "vertical_tail", sides)
    fa = _select(native_737, "fuselage_vlm_surface", sides)
    a, b, lives, aid, bid = {}, {}, {}, {}, {}

    def add(
        key, pa, pb, role, component, side, symmetric,
        *, source_proxy=None, target_proxy=None,
    ):
        template = pa if pa is not None else pb
        sa = (
            pa.surface if pa is not None
            else source_proxy if source_proxy is not None
            else template.surface
        )
        sb = (
            pb.surface if pb is not None
            else target_proxy if target_proxy is not None
            else template.surface
        )
        assert_compatible_surfaces(sa, sb)
        kwargs = dict(patch_id=key, role=role, component_id=component,
                      side=side, symmetric=symmetric, vortex_lift=template.vortex_lift)
        a[key] = SurfacePatch(surface=sa, **kwargs)
        b[key] = SurfacePatch(surface=sb, **kwargs)
        lives[key] = PatchLifecycle(key, float(pa is not None), float(pb is not None))
        if pa is not None:
            aid[key] = pa.patch_id
        if pb is not None:
            bid[key] = pb.patch_id

    vertical_tail_split = SplitMergeSurfaceCorrespondence(
        source_patch_id="central_fin:positive",
        target_patch_ids=("twin_fin:positive", "twin_fin:negative"),
        scale_to_reference=True,
    )
    twin_fin_surfaces = {
        f"twin_fin:{side}": vb[side].surface for side in sides
    }
    twin_fin_source_proxies = vertical_tail_split.split_source_surface(
        va["positive"].surface,
        twin_fin_surfaces,
    )
    central_fin_target_proxy = vertical_tail_split.merge_target_surfaces(
        twin_fin_surfaces,
        va["positive"].surface,
    )

    for side in sides:
        add(f"main:{side}", wa[side], wb[side], "wing", "main", side, True)
        add(f"horizontal_tail:{side}", ha[side], None, "horizontal_tail",
            "horizontal_tail", side, True)
        add(
            f"twin_fin:{side}", None, vb[side], "vertical_tail", "twin_fin", side, True,
            source_proxy=twin_fin_source_proxies[f"twin_fin:{side}"],
        )
        add(f"body_plane:{side}", fa[side], None, "fuselage_vlm_surface",
            "body_plane", side, True)
    add(
        "central_fin:positive", va["positive"], None, "vertical_tail",
        "central_fin", "positive", False,
        target_proxy=central_fin_target_proxy,
    )
    return WholeVehicleTransition(
        AircraftGeometry(a, name="737-canonical"),
        AircraftGeometry(b, name="BWB-canonical"),
        TopologyTransition(lives, name="737-to-BWB-whole-vehicle"),
        native_737, native_bwb, aid, bid,
        appendage_correspondences={
            "central_fin:positive": vertical_tail_split,
        },
    )



def whole_vehicle_vlm_patch_order() -> tuple[str, ...]:
    """Canonical RCAIDE VLM order: wing/tail surfaces first, fuselage planes last."""
    return (
        "main:positive", "main:negative",
        "horizontal_tail:positive", "horizontal_tail:negative",
        "central_fin:positive",
        "twin_fin:positive", "twin_fin:negative",
        "body_plane:positive", "body_plane:negative",
    )


def build_737_bwb_whole_vehicle_transition(
    vehicle_737: Any, vehicle_bwb: Any, *,
    n_spanwise_panels: int = 24, n_chordwise_panels: int = 8,
    cosine_spacing: bool = True,
) -> WholeVehicleTransition:
    """Import both native inventories (wing planforms must be initialized)."""
    a, b = (
        rcaide_vehicle_to_vlm_geometry(v, n_spanwise_panels, n_chordwise_panels,
                                      cosine_spacing=cosine_spacing)
        for v in (vehicle_737, vehicle_bwb)
    )
    return align_737_bwb_whole_vehicle(a, b)
