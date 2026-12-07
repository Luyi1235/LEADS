"""Multi-patch aircraft geometry and fixed-topology morphing.

The aircraft container is host-side metadata. Its patch surfaces are aligned
onto common parameter grids before a morph evaluation. The numerical morph
function returns point arrays rather than new SectionedSurface instances so
that JAX tracers are not converted back to NumPy.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .sections import (
    SectionedSurface,
    assert_compatible_surfaces,
    morph_section_points,
    resample_sectioned_surface,
)


@dataclass(frozen=True)
class SurfacePatch:
    """A named surface patch within an aircraft geometry."""

    patch_id: str
    role: str
    surface: SectionedSurface
    parent_id: str | None = None
    component_id: str | None = None
    side: str | None = None
    symmetric: bool = False
    vortex_lift: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.patch_id, str) or not self.patch_id.strip():
            raise ValueError("patch_id must be a non-empty string.")
        if self.patch_id != self.patch_id.strip():
            raise ValueError("patch_id must not have leading or trailing whitespace.")
        if not isinstance(self.role, str) or not self.role.strip():
            raise ValueError("role must be a non-empty string.")
        if self.role != self.role.strip():
            raise ValueError("role must not have leading or trailing whitespace.")
        if not isinstance(self.surface, SectionedSurface):
            raise TypeError("surface must be a SectionedSurface.")
        if self.parent_id is not None:
            if not isinstance(self.parent_id, str) or not self.parent_id.strip():
                raise ValueError("parent_id must be None or a non-empty string.")
            if self.parent_id == self.patch_id:
                raise ValueError("A surface patch cannot be its own parent.")
        if self.component_id is not None:
            if not isinstance(self.component_id, str) or not self.component_id.strip():
                raise ValueError("component_id must be None or a non-empty string.")
            if self.component_id != self.component_id.strip():
                raise ValueError("component_id must not have surrounding whitespace.")
        if self.side not in (None, "positive", "negative"):
            raise ValueError("side must be None, 'positive', or 'negative'.")
        if not isinstance(self.symmetric, bool):
            raise TypeError("symmetric must be a boolean.")
        if not isinstance(self.vortex_lift, bool):
            raise TypeError("vortex_lift must be a boolean.")


@dataclass(frozen=True)
class AircraftGeometry:
    """An aircraft represented by a stable collection of surface patches.

    The mapping is copied, sorted by patch ID, and made read-only. This gives
    deterministic patch ordering while allowing each patch to have its own
    spanwise and section-curve resolution.
    """

    patches: Mapping[str, SurfacePatch]
    name: str = "aircraft"

    def __post_init__(self) -> None:
        if not isinstance(self.patches, Mapping):
            raise TypeError("patches must be a mapping of patch IDs to SurfacePatch objects.")
        if not self.patches:
            raise ValueError("An AircraftGeometry must contain at least one patch.")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string.")

        normalized: dict[str, SurfacePatch] = {}
        for patch_id in sorted(self.patches):
            patch = self.patches[patch_id]
            if not isinstance(patch, SurfacePatch):
                raise TypeError(f"Patch {patch_id!r} must be a SurfacePatch.")
            if patch_id != patch.patch_id:
                raise ValueError(
                    f"Mapping key {patch_id!r} does not match "
                    f"SurfacePatch.patch_id {patch.patch_id!r}."
                )
            normalized[patch_id] = patch

        for patch_id, patch in normalized.items():
            if patch.parent_id is not None and patch.parent_id not in normalized:
                raise ValueError(
                    f"Patch {patch_id!r} references missing parent "
                    f"{patch.parent_id!r}."
                )

            seen = {patch_id}
            parent_id = patch.parent_id
            while parent_id is not None:
                if parent_id in seen:
                    raise ValueError("Surface patch parent relationships must be acyclic.")
                seen.add(parent_id)
                parent_id = normalized[parent_id].parent_id

        object.__setattr__(self, "patches", MappingProxyType(normalized))

    @property
    def patch_ids(self) -> tuple[str, ...]:
        """Return patch IDs in deterministic order."""
        return tuple(self.patches)


def resample_aircraft_geometry(
    geometry: AircraftGeometry,
    target_grids: Mapping[str, tuple[Any, Any]],
    *,
    name: str | None = None,
) -> AircraftGeometry:
    """Resample every patch onto its requested common parameter grid.

    target_grids must provide one (span_eta, curve_eta) pair for each patch.
    Call this independently for both endpoint aircraft, using exactly the
    same target grids, before morphing them.
    """
    if not isinstance(target_grids, Mapping):
        raise TypeError("target_grids must be a mapping.")
    if set(target_grids) != set(geometry.patch_ids):
        raise ValueError("target_grids must contain exactly one grid pair per patch.")

    patches: dict[str, SurfacePatch] = {}
    for patch_id in geometry.patch_ids:
        grid_pair = target_grids[patch_id]
        if not isinstance(grid_pair, (tuple, list)) or len(grid_pair) != 2:
            raise ValueError(
                f"target_grids[{patch_id!r}] must be a (span_eta, curve_eta) pair."
            )
        patch = geometry.patches[patch_id]
        resampled = resample_sectioned_surface(
            patch.surface,
            grid_pair[0],
            grid_pair[1],
        )
        patches[patch_id] = SurfacePatch(
            patch_id=patch.patch_id,
            role=patch.role,
            surface=resampled,
            parent_id=patch.parent_id,
            component_id=patch.component_id,
            side=patch.side,
            symmetric=patch.symmetric,
            vortex_lift=patch.vortex_lift,
        )

    return AircraftGeometry(
        patches=patches,
        name=geometry.name if name is None else name,
    )


def assert_compatible_aircraft_geometries(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
) -> None:
    """Check patch identity, hierarchy, role and parameter-grid compatibility."""
    if not isinstance(aircraft_a, AircraftGeometry) or not isinstance(
        aircraft_b, AircraftGeometry
    ):
        raise TypeError("Both inputs must be AircraftGeometry instances.")

    if aircraft_a.patch_ids != aircraft_b.patch_ids:
        raise ValueError(
            "The aircraft must contain the same patch IDs. "
            f"Received {aircraft_a.patch_ids} and {aircraft_b.patch_ids}."
        )

    for patch_id in aircraft_a.patch_ids:
        patch_a = aircraft_a.patches[patch_id]
        patch_b = aircraft_b.patches[patch_id]
        if patch_a.role != patch_b.role:
            raise ValueError(
                f"Patch {patch_id!r} has mismatched roles: "
                f"{patch_a.role!r} and {patch_b.role!r}."
            )
        if patch_a.parent_id != patch_b.parent_id:
            raise ValueError(
                f"Patch {patch_id!r} has mismatched parent relationships."
            )
        if patch_a.component_id != patch_b.component_id:
            raise ValueError(
                f"Patch {patch_id!r} has mismatched component identities."
            )
        if patch_a.side != patch_b.side:
            raise ValueError(
                f"Patch {patch_id!r} has mismatched component sides."
            )
        if patch_a.symmetric != patch_b.symmetric:
            raise ValueError(
                f"Patch {patch_id!r} has mismatched symmetry metadata."
            )
        if patch_a.vortex_lift != patch_b.vortex_lift:
            raise ValueError(
                f"Patch {patch_id!r} has mismatched vortex-lift settings."
            )
        assert_compatible_surfaces(patch_a.surface, patch_b.surface)


def morph_aircraft_points(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    alpha: Any,
    *,
    xp: Any | None = None,
) -> dict[str, Any]:
    """Morph corresponding patches and return patch_id -> point array.

    All patch IDs, roles, parent relationships and parameter grids are
    checked before array arithmetic. The output contains arrays only, making
    it suitable for a JAX objective when xp=jax.numpy is supplied.
    Bounds on alpha must be enforced by the caller or optimizer; do not
    call the host-side validate_morph_parameter from inside a JAX trace.
    """
    assert_compatible_aircraft_geometries(aircraft_a, aircraft_b)
    return {
        patch_id: morph_section_points(
            aircraft_a.patches[patch_id].surface.points,
            aircraft_b.patches[patch_id].surface.points,
            alpha,
            xp=xp,
        )
        for patch_id in aircraft_a.patch_ids
    }
