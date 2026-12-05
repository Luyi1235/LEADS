"""RCAIDE fuselage VLM-lattice importer.

Important: RCAIDE's current fuseform VLM routine creates a simplified
horizontal lifting-plane lattice from fuselage length and width. It does not
construct the fuselage outer-mold-line cross-section. This adapter imports
that exact aerodynamic lattice so it can be represented in the project's
fixed-grid morphing data model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..geometry.sections import SectionedSurface
from .rcaide_vlm import _spanwise_station_coordinates
from .rcaide_vlm_validation import _empty_native_vortex_distribution


def _distribution_to_fuselage_surfaces(
    fuselage: Any,
    distribution: Any,
    n_spanwise_panels: int,
    n_chordwise_panels: int,
    *,
    cosine_spacing: bool,
    name_prefix: str,
) -> dict[str, SectionedSurface]:
    """Convert the two native RCAIDE fuselage VLM sides into sectioned arrays."""
    half_width = 0.5 * float(fuselage.width)
    if not np.isfinite(half_width) or half_width <= 0.0:
        raise ValueError("fuselage.width must be finite and positive.")

    expected_shape = (
        n_spanwise_panels + 1,
        n_chordwise_panels + 1,
    )
    if not all(hasattr(distribution, field) for field in ("X", "Y", "Z")):
        raise TypeError("distribution must expose RCAIDE VLM X, Y and Z fields.")
    if not (
        len(distribution.X) == 2
        and len(distribution.Y) == 2
        and len(distribution.Z) == 2
    ):
        raise ValueError("RCAIDE fuseform VLM output must contain both sides.")

    span_stations = _spanwise_station_coordinates(
        half_width,
        n_spanwise_panels,
        cosine_spacing,
    )
    span_eta = span_stations / half_width
    curve_eta = np.linspace(0.0, 1.0, n_chordwise_panels + 1)

    surfaces: dict[str, SectionedSurface] = {}
    for side_index, side in enumerate(("positive", "negative")):
        try:
            x = np.asarray(distribution.X[side_index], dtype=float).reshape(expected_shape)
            y = np.asarray(distribution.Y[side_index], dtype=float).reshape(expected_shape)
            z = np.asarray(distribution.Z[side_index], dtype=float).reshape(expected_shape)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Native RCAIDE fuselage VLM nodes for {side} side have an "
                f"unexpected shape; expected {expected_shape}."
            ) from error

        points = np.stack((x, y, z), axis=-1)
        surfaces[side] = SectionedSurface(
            span_eta=span_eta,
            curve_eta=curve_eta,
            points=points,
            name=f"{name_prefix}_{side}_vlm_surface",
        )

    return surfaces


def rcaide_fuselage_to_sectioned_surfaces(
    fuselage: Any,
    n_spanwise_panels: int,
    n_chordwise_panels: int,
    *,
    cosine_spacing: bool = True,
    name_prefix: str | None = None,
) -> dict[str, SectionedSurface]:
    """Import both sides of RCAIDE's simplified fuselage VLM lifting plane.

    This calls RCAIDE's native generate_fuseform_vortex_distribution function.
    The returned positive and negative SectionedSurface objects contain
    exactly the node coordinates used by that routine, subject to the
    selected panel counts and spacing.

    This is not a full-thickness fuselage skin or an outer-mold-line importer.
    The current RCAIDE fuseform VLM routine models the fuselage contribution
    as a thin horizontal lifting plane.
    """
    if isinstance(n_spanwise_panels, bool) or int(n_spanwise_panels) != n_spanwise_panels:
        raise ValueError("n_spanwise_panels must be a positive integer.")
    if isinstance(n_chordwise_panels, bool) or int(n_chordwise_panels) != n_chordwise_panels:
        raise ValueError("n_chordwise_panels must be a positive integer.")
    n_spanwise_panels = int(n_spanwise_panels)
    n_chordwise_panels = int(n_chordwise_panels)
    if n_spanwise_panels < 1 or n_chordwise_panels < 1:
        raise ValueError("VLM panel counts must be positive.")

    try:
        import RCAIDE
        from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_fuseform_vortex_distribution import (
            generate_fuseform_vortex_distribution,
        )
    except ImportError as error:
        raise ImportError(
            "RCAIDE is required to import a native fuselage VLM lattice. "
            "Install the pinned upstream RCAIDE source and its dependencies."
        ) from error

    if not isinstance(fuselage, RCAIDE.Library.Components.Fuselages.Fuselage):
        raise TypeError(
            "fuselage must be an RCAIDE.Library.Components.Fuselages.Fuselage."
        )

    distribution = _empty_native_vortex_distribution()
    distribution.n_f = 0
    generate_fuseform_vortex_distribution(
        distribution,
        fuselage,
        n_chordwise_panels,
        n_spanwise_panels,
        bool(cosine_spacing),
    )

    return _distribution_to_fuselage_surfaces(
        fuselage,
        distribution,
        n_spanwise_panels,
        n_chordwise_panels,
        cosine_spacing=bool(cosine_spacing),
        name_prefix=name_prefix or getattr(fuselage, "tag", "fuselage"),
    )
