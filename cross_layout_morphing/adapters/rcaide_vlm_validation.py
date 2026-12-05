"""Native RCAIDE VLM node-parity validation helpers.

These helpers deliberately call RCAIDE's own wing_lattice_layout and
generate_wing_vortex_distribution functions. They are integration validators,
not part of the JAX-traced geometry kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..geometry.sections import SectionedSurface
from .rcaide_vlm import rcaide_wing_to_sectioned_surface


@dataclass(frozen=True)
class VLMNodeParityReport:
    """Numerical comparison between imported and native RCAIDE VLM nodes."""

    side: str
    node_count: int
    max_absolute_error: float
    rms_error: float
    absolute_tolerance: float
    relative_tolerance: float
    passed: bool


def compare_vlm_node_arrays(
    imported_surface: SectionedSurface,
    native_points: Any,
    *,
    side: str = "positive",
    atol: float = 1.0e-10,
    rtol: float = 1.0e-10,
) -> VLMNodeParityReport:
    """Compare an imported sectioned surface with native VLM node coordinates."""
    if not isinstance(imported_surface, SectionedSurface):
        raise TypeError("imported_surface must be a SectionedSurface.")
    if side not in ("positive", "negative"):
        raise ValueError("side must be either 'positive' or 'negative'.")

    native = np.asarray(native_points, dtype=float)
    if native.shape != imported_surface.points.shape:
        raise ValueError(
            "Native VLM nodes must have the same shape as the imported surface: "
            f"{imported_surface.points.shape} versus {native.shape}."
        )
    if not np.all(np.isfinite(native)):
        raise ValueError("Native VLM nodes must contain only finite coordinates.")

    absolute_tolerance = float(atol)
    relative_tolerance = float(rtol)
    if (
        not np.isfinite(absolute_tolerance)
        or not np.isfinite(relative_tolerance)
        or absolute_tolerance < 0.0
        or relative_tolerance < 0.0
    ):
        raise ValueError("atol and rtol must be finite and non-negative.")

    difference = imported_surface.points - native
    max_error = float(np.max(np.abs(difference)))
    rms_error = float(np.sqrt(np.mean(difference * difference)))
    passed = bool(
        np.allclose(
            imported_surface.points,
            native,
            atol=absolute_tolerance,
            rtol=relative_tolerance,
        )
    )
    return VLMNodeParityReport(
        side=side,
        node_count=int(native.shape[0] * native.shape[1]),
        max_absolute_error=max_error,
        rms_error=rms_error,
        absolute_tolerance=absolute_tolerance,
        relative_tolerance=relative_tolerance,
        passed=passed,
    )


def _empty_native_vortex_distribution() -> Any:
    """Build the accumulator required by RCAIDE's wing-only VLM generator."""
    try:
        from RCAIDE.Framework.Core import Data
    except ImportError as error:
        raise ImportError(
            "RCAIDE must be importable to run native VLM parity validation."
        ) from error

    distribution = Data()
    case_fields = (
        "XAH", "YAH", "ZAH", "XBH", "YBH", "ZBH", "XCH", "YCH", "ZCH",
        "XA1", "YA1", "ZA1", "XA2", "YA2", "ZA2",
        "XB1", "YB1", "ZB1", "XB2", "YB2", "ZB2",
        "XAC", "YAC", "ZAC", "XBC", "YBC", "ZBC",
        "XC", "YC", "ZC", "X", "Y", "Z", "CS", "DY",
        "surface_ID", "surface_ID_full", "panels_per_strip",
        "chordwise_panel_number", "leading_edge_indices",
        "trailing_edge_indices", "exposed_leading_edge_flag",
    )
    for field in case_fields:
        distribution[field] = []

    distribution.vortex_lift = []
    distribution.counter = 0
    distribution.n_w = 0
    distribution.n_f = 0
    distribution.n_cp = 0
    distribution.n_sw = np.array([], dtype=np.int16)
    distribution.n_cw = np.array([], dtype=np.int16)
    distribution.chordwise_breaks = np.array([], dtype=np.int32)
    distribution.spanwise_breaks = np.array([], dtype=np.int32)
    distribution.symmetric_wings = np.array([], dtype=np.int32)
    distribution.vertical_wing = np.array([], dtype=np.int32)
    distribution.horizontal_tail = np.array([], dtype=np.int32)
    distribution.wing_areas = []
    return distribution


def validate_rcaide_wing_vlm_nodes(
    wing: Any,
    n_spanwise_panels: int,
    n_chordwise_panels: int,
    *,
    cosine_spacing: bool = True,
    side: str = "positive",
    atol: float = 1.0e-10,
    rtol: float = 1.0e-10,
) -> VLMNodeParityReport:
    """Run RCAIDE's native wing VLM generator and compare every surface node.

    RCAIDE must be importable. The comparison is performed for the requested
    side and includes the native symmetry transformation of wing.origin.
    Only the clean, undeflected camber-line lattice supported by the adapter
    can be validated.
    """
    if side not in ("positive", "negative"):
        raise ValueError("side must be either 'positive' or 'negative'.")
    if isinstance(n_spanwise_panels, bool) or int(n_spanwise_panels) != n_spanwise_panels:
        raise ValueError("n_spanwise_panels must be a positive integer.")
    if isinstance(n_chordwise_panels, bool) or int(n_chordwise_panels) != n_chordwise_panels:
        raise ValueError("n_chordwise_panels must be a positive integer.")
    n_spanwise_panels = int(n_spanwise_panels)
    n_chordwise_panels = int(n_chordwise_panels)
    if n_spanwise_panels < 1 or n_chordwise_panels < 1:
        raise ValueError("VLM panel counts must be positive.")

    try:
        from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_wing_vortex_distribution import (
            generate_wing_vortex_distribution,
            wing_lattice_layout,
        )
    except ImportError as error:
        raise ImportError(
            "RCAIDE's VLM generator is unavailable. Install the pinned upstream "
            "RCAIDE source before running this integration validation."
        ) from error

    xz_symmetric = bool(getattr(wing, "xz_plane_symmetric", False))
    if side == "negative" and not xz_symmetric:
        raise ValueError(
            "A negative-side comparison requires an xz-symmetric wing."
        )

    spacing = bool(cosine_spacing)
    layout = wing_lattice_layout(
        wing,
        n_chordwise_panels,
        n_spanwise_panels,
        spacing,
    )
    imported = rcaide_wing_to_sectioned_surface(
        wing,
        n_spanwise_panels,
        n_chordwise_panels,
        cosine_spacing=spacing,
        side=side,
        layout=layout,
    )

    distribution = _empty_native_vortex_distribution()
    generate_wing_vortex_distribution(
        distribution,
        wing,
        n_chordwise_panels,
        n_spanwise_panels,
        spacing,
        layout=layout,
    )

    side_index = 1 if side == "negative" else 0
    if side_index >= len(distribution.X):
        raise RuntimeError(
            "RCAIDE did not generate the requested wing side in its VLM distribution."
        )

    expected_shape = (n_spanwise_panels + 1, n_chordwise_panels + 1)
    native_points = np.stack(
        (
            np.asarray(distribution.X[side_index]).reshape(expected_shape),
            np.asarray(distribution.Y[side_index]).reshape(expected_shape),
            np.asarray(distribution.Z[side_index]).reshape(expected_shape),
        ),
        axis=-1,
    )
    return compare_vlm_node_arrays(
        imported,
        native_points,
        side=side,
        atol=atol,
        rtol=rtol,
    )
