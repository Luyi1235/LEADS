"""Local-frame surface correspondence for appendage split/merge morphing.

These helpers are host-side preprocessing operations. They create valid,
fixed-grid proxy surfaces for topology-changing components; the differentiable
morph kernel still operates only on the resulting NumPy point arrays.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from .sections import SectionedSurface, resample_sectioned_surface


@dataclass(frozen=True)
class _SurfaceFrame:
    origin: np.ndarray
    basis: np.ndarray
    chord_length: float
    span_length: float


def _surface_frame(surface: SectionedSurface) -> _SurfaceFrame:
    if not isinstance(surface, SectionedSurface):
        raise TypeError("surface must be a SectionedSurface.")
    points = np.asarray(surface.points, dtype=float)
    origin = points[0, 0]
    chord_vector = points[0, -1] - origin
    span_vector = points[-1, 0] - origin
    chord_length = float(np.linalg.norm(chord_vector))
    if not np.isfinite(chord_length) or chord_length <= 1.0e-12:
        raise ValueError(f"{surface.name} has a degenerate root chord.")

    chord_axis = chord_vector / chord_length
    span_orthogonal = span_vector - np.dot(span_vector, chord_axis) * chord_axis
    span_length = float(np.linalg.norm(span_orthogonal))
    if not np.isfinite(span_length) or span_length <= 1.0e-12:
        raise ValueError(f"{surface.name} has a degenerate span direction.")

    span_axis = span_orthogonal / span_length
    normal_axis = np.cross(chord_axis, span_axis)
    normal_length = float(np.linalg.norm(normal_axis))
    if not np.isfinite(normal_length) or normal_length <= 1.0e-12:
        raise ValueError(f"{surface.name} has a degenerate local frame.")
    normal_axis /= normal_length

    basis = np.column_stack((chord_axis, span_axis, normal_axis))
    if not np.all(np.isfinite(basis)) or np.linalg.det(basis) <= 0.0:
        raise ValueError(f"{surface.name} has an invalid local frame.")
    return _SurfaceFrame(
        origin=np.array(origin, dtype=float, copy=True),
        basis=basis,
        chord_length=chord_length,
        span_length=span_length,
    )


def map_surface_to_reference_frame(
    source: SectionedSurface,
    reference: SectionedSurface,
    *,
    scale_to_reference: bool = True,
    name: str | None = None,
) -> SectionedSurface:
    """Transfer a surface shape into another surface's root-local frame.

    The source is first resampled onto the reference's normalized parameter
    grid. Its root leading edge, chord axis and span axis are then aligned with
    the reference. When scale_to_reference is true, chord and span extents are
    also matched; the local normal coordinate uses the chord scale.

    This is intended for continuation/proxy geometry during component birth,
    death, splitting or merging. It is not a structural load path or a claim
    that the two components are physically interchangeable.
    """
    if not isinstance(scale_to_reference, bool):
        raise TypeError("scale_to_reference must be a boolean.")
    source_frame = _surface_frame(source)
    reference_frame = _surface_frame(reference)
    sampled = resample_sectioned_surface(
        source,
        reference.span_eta,
        reference.curve_eta,
        name=source.name if name is None else name,
    )

    local = (sampled.points - source_frame.origin) @ source_frame.basis
    if scale_to_reference:
        chord_scale = reference_frame.chord_length / source_frame.chord_length
        span_scale = reference_frame.span_length / source_frame.span_length
        local = local * np.asarray(
            (chord_scale, span_scale, chord_scale), dtype=float
        )
    mapped = local @ reference_frame.basis.T + reference_frame.origin
    return SectionedSurface(
        span_eta=reference.span_eta,
        curve_eta=reference.curve_eta,
        points=mapped,
        name=source.name if name is None else name,
    )


def split_surface_to_reference_frames(
    source: SectionedSurface,
    references: Mapping[str, SectionedSurface],
    *,
    scale_to_reference: bool = True,
) -> Mapping[str, SectionedSurface]:
    """Create one source proxy in each target patch's local frame."""
    if not isinstance(references, Mapping) or not references:
        raise ValueError("references must be a non-empty mapping.")
    output = {
        patch_id: map_surface_to_reference_frame(
            source,
            reference,
            scale_to_reference=scale_to_reference,
            name=f"{source.name}_proxy_for_{patch_id}",
        )
        for patch_id, reference in references.items()
    }
    return MappingProxyType(output)


def merge_surfaces_to_reference_frame(
    sources: Mapping[str, SectionedSurface],
    reference: SectionedSurface,
    *,
    weights: Mapping[str, float] | Sequence[float] | None = None,
    scale_to_reference: bool = True,
    name: str | None = None,
) -> SectionedSurface:
    """Map multiple surfaces into one reference frame and blend their points.

    Weights must be finite, non-negative and have a positive sum. They are
    normalized internally. Each source is resampled and scaled to the
    reference's chord/span extents before averaging.
    """
    if not isinstance(sources, Mapping) or not sources:
        raise ValueError("sources must be a non-empty mapping.")
    keys = tuple(sources)
    if weights is None:
        weight_values = np.ones(len(keys), dtype=float)
    elif isinstance(weights, Mapping):
        if set(weights) != set(keys):
            raise ValueError("weights mapping must contain exactly the source keys.")
        weight_values = np.asarray([weights[key] for key in keys], dtype=float)
    else:
        weight_values = np.asarray(weights, dtype=float)
        if weight_values.shape != (len(keys),):
            raise ValueError("weights must contain one value per source surface.")

    if (
        not np.all(np.isfinite(weight_values))
        or np.any(weight_values < 0.0)
        or float(np.sum(weight_values)) <= 0.0
    ):
        raise ValueError("weights must be finite, non-negative and have a positive sum.")
    weight_values = weight_values / np.sum(weight_values)

    mapped = [
        map_surface_to_reference_frame(
            sources[key],
            reference,
            scale_to_reference=scale_to_reference,
            name=f"{sources[key].name}_mapped_to_{reference.name}",
        )
        for key in keys
    ]
    points = np.zeros_like(reference.points, dtype=float)
    for weight, surface in zip(weight_values, mapped):
        points += float(weight) * surface.points
    return SectionedSurface(
        span_eta=reference.span_eta,
        curve_eta=reference.curve_eta,
        points=points,
        name=reference.name if name is None else name,
    )


@dataclass(frozen=True)
class SplitMergeSurfaceCorrespondence:
    """Declare one source patch that splits into multiple target patches."""

    source_patch_id: str
    target_patch_ids: tuple[str, ...]
    scale_to_reference: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.source_patch_id, str) or not self.source_patch_id.strip():
            raise ValueError("source_patch_id must be a non-empty string.")
        if self.source_patch_id != self.source_patch_id.strip():
            raise ValueError("source_patch_id must not have surrounding whitespace.")
        targets = tuple(self.target_patch_ids)
        if not targets or any(
            not isinstance(value, str) or not value.strip() for value in targets
        ):
            raise ValueError("target_patch_ids must contain non-empty strings.")
        if len(set(targets)) != len(targets):
            raise ValueError("target_patch_ids must be unique.")
        if self.source_patch_id in targets:
            raise ValueError("A split/merge source patch cannot target itself.")
        if not isinstance(self.scale_to_reference, bool):
            raise TypeError("scale_to_reference must be a boolean.")
        object.__setattr__(self, "target_patch_ids", targets)

    def split_source_surface(
        self,
        source: SectionedSurface,
        target_surfaces: Mapping[str, SectionedSurface],
    ) -> Mapping[str, SectionedSurface]:
        """Map one source appendage into each target patch's local frame."""
        if set(target_surfaces) != set(self.target_patch_ids):
            raise ValueError("target_surfaces must match target_patch_ids exactly.")
        return split_surface_to_reference_frames(
            source,
            target_surfaces,
            scale_to_reference=self.scale_to_reference,
        )

    def merge_target_surfaces(
        self,
        target_surfaces: Mapping[str, SectionedSurface],
        source_reference: SectionedSurface,
        *,
        weights: Mapping[str, float] | Sequence[float] | None = None,
    ) -> SectionedSurface:
        """Blend target appendages into a continuation proxy for the source."""
        if set(target_surfaces) != set(self.target_patch_ids):
            raise ValueError("target_surfaces must match target_patch_ids exactly.")
        return merge_surfaces_to_reference_frame(
            target_surfaces,
            source_reference,
            weights=weights,
            scale_to_reference=self.scale_to_reference,
            name=f"{source_reference.name}_merged_target_proxy",
        )


__all__ = [
    "SplitMergeSurfaceCorrespondence",
    "map_surface_to_reference_frame",
    "merge_surfaces_to_reference_frame",
    "split_surface_to_reference_frames",
]
