"""Explicit source-to-canonical patch correspondence for cross-layout morphing.

This module does not infer physical correspondence. It applies a researcher-
specified map from source patches and span intervals to a common patch set,
then resamples each pair onto fixed parameter grids for NumPy/JAX morphing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .aircraft import (
    AircraftGeometry,
    SurfacePatch,
    assert_compatible_aircraft_geometries,
)
from .sections import (
    SectionedSurface,
    resample_sectioned_surface,
    slice_sectioned_surface,
)


@dataclass(frozen=True)
class PatchSource:
    """Select and orient a spanwise region from one source aircraft patch."""

    patch_id: str
    span_interval: tuple[float, float] = (0.0, 1.0)
    reverse_span: bool = False
    reverse_curve: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.patch_id, str) or not self.patch_id.strip():
            raise ValueError("PatchSource.patch_id must be a non-empty string.")
        if self.patch_id != self.patch_id.strip():
            raise ValueError("PatchSource.patch_id must not have surrounding whitespace.")
        if (
            not isinstance(self.span_interval, (tuple, list))
            or len(self.span_interval) != 2
        ):
            raise ValueError("span_interval must be a (start, end) pair.")
        start, end = (float(value) for value in self.span_interval)
        if (
            not np.isfinite(start)
            or not np.isfinite(end)
            or start < 0.0
            or end > 1.0
            or not start < end
        ):
            raise ValueError("span_interval must satisfy 0 <= start < end <= 1.")
        if not isinstance(self.reverse_span, bool) or not isinstance(
            self.reverse_curve, bool
        ):
            raise TypeError("reverse_span and reverse_curve must be booleans.")
        object.__setattr__(self, "span_interval", (start, end))


@dataclass(frozen=True)
class PatchCorrespondence:
    """Map one canonical patch to a selected region in each endpoint layout."""

    patch_id: str
    role: str
    source_a: PatchSource
    source_b: PatchSource
    n_span: int
    n_curve: int
    parent_id: str | None = None
    vortex_lift: bool | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.patch_id, str) or not self.patch_id.strip():
            raise ValueError("PatchCorrespondence.patch_id must be non-empty.")
        if self.patch_id != self.patch_id.strip():
            raise ValueError("PatchCorrespondence.patch_id must not have surrounding whitespace.")
        if not isinstance(self.role, str) or not self.role.strip():
            raise ValueError("PatchCorrespondence.role must be non-empty.")
        if self.role != self.role.strip():
            raise ValueError("PatchCorrespondence.role must not have surrounding whitespace.")
        if not isinstance(self.source_a, PatchSource) or not isinstance(
            self.source_b, PatchSource
        ):
            raise TypeError("source_a and source_b must be PatchSource objects.")
        if isinstance(self.n_span, bool) or int(self.n_span) != self.n_span or self.n_span < 2:
            raise ValueError("n_span must be an integer of at least 2.")
        if isinstance(self.n_curve, bool) or int(self.n_curve) != self.n_curve or self.n_curve < 2:
            raise ValueError("n_curve must be an integer of at least 2.")
        if self.parent_id is not None:
            if not isinstance(self.parent_id, str) or not self.parent_id.strip():
                raise ValueError("parent_id must be None or a non-empty string.")
            if self.parent_id == self.patch_id:
                raise ValueError("A canonical patch cannot be its own parent.")
        if self.vortex_lift is not None and not isinstance(self.vortex_lift, bool):
            raise TypeError("vortex_lift must be None or a boolean.")


def _select_and_resample(
    source_surface: SectionedSurface,
    source: PatchSource,
    *,
    n_span: int,
    n_curve: int,
    name: str,
) -> SectionedSurface:
    selected = slice_sectioned_surface(
        source_surface,
        source.span_interval[0],
        source.span_interval[1],
        name=f"{name}_selected",
    )
    points = selected.points
    if source.reverse_span:
        points = points[::-1, :, :]
    if source.reverse_curve:
        points = points[:, ::-1, :]

    oriented = SectionedSurface(
        span_eta=selected.span_eta,
        curve_eta=selected.curve_eta,
        points=points,
        name=name,
    )
    return resample_sectioned_surface(
        oriented,
        np.linspace(0.0, 1.0, n_span),
        np.linspace(0.0, 1.0, n_curve),
        name=name,
    )


def build_corresponding_aircraft_pair(
    aircraft_a: AircraftGeometry,
    aircraft_b: AircraftGeometry,
    correspondences: Mapping[str, PatchCorrespondence],
) -> tuple[AircraftGeometry, AircraftGeometry]:
    """Build two fixed-topology AircraftGeometry objects from explicit mappings.

    Each correspondence may select a different source patch and spanwise
    interval in each endpoint aircraft. Both selected regions are resampled
    to the correspondence's fixed n_span and n_curve grids.

    The canonical role and parent relationship are supplied by the mapping,
    not inherited from the source component types. This allows, for example,
    a conventional fuselage VLM lifting plane to be mapped to the centerbody
    region of a Blended_Wing_Body VLM surface. Such a mapping is only a
    geometric correspondence hypothesis and still requires physical and
    aerodynamic validation.
    """
    if not isinstance(aircraft_a, AircraftGeometry) or not isinstance(
        aircraft_b, AircraftGeometry
    ):
        raise TypeError("Both endpoint inputs must be AircraftGeometry objects.")
    if not isinstance(correspondences, Mapping) or not correspondences:
        raise ValueError("correspondences must be a non-empty mapping.")

    patches_a: dict[str, SurfacePatch] = {}
    patches_b: dict[str, SurfacePatch] = {}

    for canonical_id in sorted(correspondences):
        correspondence = correspondences[canonical_id]
        if not isinstance(correspondence, PatchCorrespondence):
            raise TypeError(
                f"Correspondence {canonical_id!r} must be a PatchCorrespondence."
            )
        if canonical_id != correspondence.patch_id:
            raise ValueError(
                f"Mapping key {canonical_id!r} does not match canonical patch ID "
                f"{correspondence.patch_id!r}."
            )

        if correspondence.source_a.patch_id not in aircraft_a.patches:
            raise KeyError(
                f"Source patch {correspondence.source_a.patch_id!r} is missing "
                "from aircraft_a."
            )
        if correspondence.source_b.patch_id not in aircraft_b.patches:
            raise KeyError(
                f"Source patch {correspondence.source_b.patch_id!r} is missing "
                "from aircraft_b."
            )

        source_patch_a = aircraft_a.patches[correspondence.source_a.patch_id]
        source_patch_b = aircraft_b.patches[correspondence.source_b.patch_id]
        if correspondence.vortex_lift is None:
            if source_patch_a.vortex_lift != source_patch_b.vortex_lift:
                raise ValueError(
                    f"Patch {canonical_id!r} maps source patches with different "
                    "vortex_lift settings; specify PatchCorrespondence.vortex_lift "
                    "explicitly to choose the canonical aerodynamic model."
                )
            canonical_vortex_lift = source_patch_a.vortex_lift
        else:
            canonical_vortex_lift = correspondence.vortex_lift

        surface_a = _select_and_resample(
            source_patch_a.surface,
            correspondence.source_a,
            n_span=int(correspondence.n_span),
            n_curve=int(correspondence.n_curve),
            name=f"{canonical_id}_layout_a",
        )
        surface_b = _select_and_resample(
            source_patch_b.surface,
            correspondence.source_b,
            n_span=int(correspondence.n_span),
            n_curve=int(correspondence.n_curve),
            name=f"{canonical_id}_layout_b",
        )

        patches_a[canonical_id] = SurfacePatch(
            patch_id=canonical_id,
            role=correspondence.role,
            surface=surface_a,
            parent_id=correspondence.parent_id,
            component_id=canonical_id,
            vortex_lift=canonical_vortex_lift,
        )
        patches_b[canonical_id] = SurfacePatch(
            patch_id=canonical_id,
            role=correspondence.role,
            surface=surface_b,
            parent_id=correspondence.parent_id,
            component_id=canonical_id,
            vortex_lift=canonical_vortex_lift,
        )

    aligned_a = AircraftGeometry(
        patches=patches_a,
        name=f"{aircraft_a.name}_canonical",
    )
    aligned_b = AircraftGeometry(
        patches=patches_b,
        name=f"{aircraft_b.name}_canonical",
    )
    assert_compatible_aircraft_geometries(aligned_a, aligned_b)
    return aligned_a, aligned_b
