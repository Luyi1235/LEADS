"""Symmetric outer-wing tip twist for the canonical four-patch morph."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .aircraft import AircraftGeometry


def apply_endpoint_preserving_tip_twist(
    points: Mapping[str, Any],
    geometry: AircraftGeometry,
    alpha: Any,
    tip_twist_deg: Any,
    *,
    xp: Any = np,
) -> dict[str, Any]:
    """Rotate outer-wing sections about their quarter-chord, around global Y.

    The first three span stations are unchanged, preserving the existing
    three-point seam derivative. A quintic ramp starts at the third station
    and reaches the specified tip angle at the final station, multiplied by
    16*alpha**2*(1-alpha)**2. The same angle is applied on both half-wings.
    Positive angle follows the RCAIDE wing twist rotation convention.
    """
    if set(points) != set(geometry.patch_ids):
        raise ValueError("Point arrays must match the geometry patch IDs.")
    if xp is np:
        if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must lie in [0, 1].")
        if not np.isfinite(tip_twist_deg):
            raise ValueError("tip_twist_deg must be finite.")
    output = {}
    envelope = 16.0 * alpha**2 * (1.0-alpha)**2
    for key, patch in geometry.patches.items():
        p = xp.asarray(points[key])
        if p.shape != patch.surface.points.shape:
            raise ValueError(f"Point shape mismatch for {key}.")
        if key not in ("outer_wing:positive", "outer_wing:negative"):
            output[key] = p
            continue
        eta = patch.surface.span_eta
        if len(eta) < 4:
            raise ValueError("Outer-wing twist needs at least four span stations.")
        t = xp.asarray(np.clip((eta-eta[2])/(eta[-1]-eta[2]), 0.0, 1.0))
        ramp = t**3 * (10.0-15.0*t+6.0*t**2)
        angle = (np.pi/180.0) * tip_twist_deg * envelope * ramp[:, None]
        pivot = 0.75*p[:, :1, :] + 0.25*p[:, -1:, :]
        dx, dz = p[..., 0]-pivot[..., 0], p[..., 2]-pivot[..., 2]
        # Add the rotation increment to the original coordinates. The
        # increment is identically zero for zero angle, including endpoints.
        c, sn = xp.cos(angle)-1.0, xp.sin(angle)
        output[key] = xp.stack((
            p[..., 0] + c*dx + sn*dz,
            p[..., 1],
            p[..., 2] - sn*dx + c*dz,
        ), axis=-1)
    return output
