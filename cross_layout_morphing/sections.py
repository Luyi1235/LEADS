"""Fixed-topology section fields and differentiable cross-layout morphing."""
from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np


class SectionLayout(NamedTuple):
    """Canonical horizontal lifting-surface representation.

    span is the represented semi-span for an XZ-symmetric RCAIDE wing, or the
    represented projected span for a one-sided non-symmetric wing. leading_edge
    offsets are normalized by span; camber is normalized by local chord.
    """

    span: Any
    root_chord: Any
    origin: Any
    eta: Any
    xi: Any
    chord_ratio: Any
    leading_edge_x: Any
    leading_edge_z: Any
    twist: Any
    camber: Any


def _namespace(*values: Any, xp: Any = None) -> Any:
    """Select NumPy or JAX NumPy without importing JAX on the NumPy path."""
    if xp is not None:
        return xp
    for value in values:
        module = type(value).__module__
        if module.startswith(("jax", "jaxlib")) or hasattr(value, "aval"):
            import jax.numpy as jnp
            return jnp
    return np


def make_section_layout(
    *, span: float, root_chord: float, origin: Any, eta: Any, xi: Any,
    chord_ratio: Any, leading_edge_x: Any, leading_edge_z: Any,
    twist: Any, camber: Any, validate: bool = True,
) -> SectionLayout:
    """Create a NumPy-backed layout and validate its shape and geometry."""
    layout = SectionLayout(
        float(span), float(root_chord), np.asarray(origin, dtype=float).reshape(3),
        np.asarray(eta, dtype=float), np.asarray(xi, dtype=float),
        np.asarray(chord_ratio, dtype=float), np.asarray(leading_edge_x, dtype=float),
        np.asarray(leading_edge_z, dtype=float), np.asarray(twist, dtype=float),
        np.asarray(camber, dtype=float),
    )
    _check_shapes(layout)
    if validate:
        assert_geometry_valid(layout)
    return layout


def _check_shapes(layout: SectionLayout) -> None:
    n_eta, n_xi = int(layout.eta.shape[0]), int(layout.xi.shape[0])
    if layout.origin.shape != (3,):
        raise ValueError(f"origin must have shape (3,), got {layout.origin.shape}")
    for name in ("chord_ratio", "leading_edge_x", "leading_edge_z", "twist"):
        if getattr(layout, name).shape != (n_eta,):
            raise ValueError(f"{name} must have shape ({n_eta},)")
    if layout.camber.shape != (n_eta, n_xi):
        raise ValueError(f"camber must have shape ({n_eta}, {n_xi})")
    if n_eta < 2 or n_xi < 2:
        raise ValueError("eta and xi grids must each contain at least two points")


def assert_compatible_grids(a: SectionLayout, b: SectionLayout) -> None:
    """Raise unless two layouts share exactly the same canonical grid."""
    if a.eta.shape != b.eta.shape or a.xi.shape != b.xi.shape:
        raise ValueError("layouts must be resampled to the same eta/xi shapes")
    if not np.allclose(np.asarray(a.eta), np.asarray(b.eta), rtol=0.0, atol=1e-12):
        raise ValueError("layouts must use identical eta grids before morphing")
    if not np.allclose(np.asarray(a.xi), np.asarray(b.xi), rtol=0.0, atol=1e-12):
        raise ValueError("layouts must use identical xi grids before morphing")


def resample_layout(layout: SectionLayout, eta: Any, xi: Any, *, xp: Any = None) -> SectionLayout:
    """Resample onto common normalized span/chord grids with fixed output shapes."""
    xp = _namespace(layout.span, layout.eta, eta, xp=xp)
    eta_new, xi_new = xp.asarray(eta, dtype=float), xp.asarray(xi, dtype=float)
    eta_old, xi_old = xp.asarray(layout.eta, dtype=float), xp.asarray(layout.xi, dtype=float)
    fields = {
        name: xp.interp(eta_new, eta_old, xp.asarray(getattr(layout, name), dtype=float))
        for name in ("chord_ratio", "leading_edge_x", "leading_edge_z", "twist")
    }
    camber = xp.asarray(layout.camber, dtype=float)
    camber_span = xp.stack(
        [xp.interp(eta_new, eta_old, camber[:, j]) for j in range(camber.shape[1])],
        axis=1,
    )
    camber_new = xp.stack(
        [xp.interp(xi_new, xi_old, camber_span[i, :]) for i in range(camber_span.shape[0])],
        axis=0,
    )
    return SectionLayout(
        xp.asarray(layout.span, dtype=float), xp.asarray(layout.root_chord, dtype=float),
        xp.asarray(layout.origin, dtype=float), eta_new, xi_new,
        fields["chord_ratio"], fields["leading_edge_x"], fields["leading_edge_z"],
        fields["twist"], camber_new,
    )


def blend_layouts(a: SectionLayout, b: SectionLayout, fraction: Any, *, xp: Any = None) -> SectionLayout:
    """Linearly morph two layouts on the same fixed grid; fraction 0/1 gives a/b.

    The fraction is not clipped, so callers explicitly control extrapolation.
    Call assert_compatible_grids before non-JIT workflows with unrelated inputs.
    """
    for name in ("eta", "xi", "camber", "chord_ratio", "leading_edge_x", "leading_edge_z", "twist"):
        if getattr(a, name).shape != getattr(b, name).shape:
            raise ValueError(f"layouts have incompatible {name} shapes")
    xp = _namespace(a.span, b.span, fraction, xp=xp)
    t = xp.asarray(fraction, dtype=float)
    omt = 1.0 - t

    def mix(left: Any, right: Any) -> Any:
        return omt * xp.asarray(left, dtype=float) + t * xp.asarray(right, dtype=float)

    return SectionLayout(
        mix(a.span, b.span), mix(a.root_chord, b.root_chord), mix(a.origin, b.origin),
        xp.asarray(a.eta, dtype=float), xp.asarray(a.xi, dtype=float),
        mix(a.chord_ratio, b.chord_ratio), mix(a.leading_edge_x, b.leading_edge_x),
        mix(a.leading_edge_z, b.leading_edge_z), mix(a.twist, b.twist), mix(a.camber, b.camber),
    )


def surface_mesh(layout: SectionLayout, *, xp: Any = None) -> Any:
    """Evaluate the camber surface as XYZ coordinates with shape (n_eta,n_xi,3).

    The twist transform matches RCAIDE's positive-twist convention and rotates
    each chordwise point about its local leading edge.
    """
    xp = _namespace(layout.span, layout.eta, layout.camber, xp=xp)
    span = xp.asarray(layout.span, dtype=float)
    root_chord = xp.asarray(layout.root_chord, dtype=float)
    origin = xp.asarray(layout.origin, dtype=float)
    eta, xi = xp.asarray(layout.eta, dtype=float), xp.asarray(layout.xi, dtype=float)
    chord = root_chord * xp.asarray(layout.chord_ratio, dtype=float)
    theta = xp.asarray(layout.twist, dtype=float)[:, None]
    x_le = origin[0] + span * xp.asarray(layout.leading_edge_x, dtype=float)
    z_le = origin[2] + span * xp.asarray(layout.leading_edge_z, dtype=float)
    x_local = xi[None, :] * chord[:, None]
    z_local = xp.asarray(layout.camber, dtype=float) * chord[:, None]
    c, s = xp.cos(theta), xp.sin(theta)
    x = x_le[:, None] + c * x_local + s * z_local
    z = z_le[:, None] - s * x_local + c * z_local
    y = xp.broadcast_to((origin[1] + span * eta)[:, None], x.shape)
    return xp.stack((x, y, z), axis=-1)


def geometry_validity(layout: SectionLayout, *, min_chord_ratio: float = 1e-4, xp: Any = None) -> dict[str, Any]:
    """Return array-valued checks that can be evaluated inside a JAX trace."""
    xp = _namespace(layout.span, layout.eta, layout.camber, xp=xp)
    eta, xi = xp.asarray(layout.eta, dtype=float), xp.asarray(layout.xi, dtype=float)
    values = (
        xp.asarray(layout.span), xp.asarray(layout.root_chord), xp.asarray(layout.origin),
        eta, xi, xp.asarray(layout.chord_ratio), xp.asarray(layout.leading_edge_x),
        xp.asarray(layout.leading_edge_z), xp.asarray(layout.twist), xp.asarray(layout.camber),
    )
    finite = xp.asarray(True)
    for value in values:
        finite = finite & xp.all(xp.isfinite(value))
    return {
        "finite": finite,
        "positive_span": xp.asarray(layout.span) > 0.0,
        "positive_root_chord": xp.asarray(layout.root_chord) > 0.0,
        "positive_chord": xp.all(xp.asarray(layout.chord_ratio) > min_chord_ratio),
        "eta_in_bounds": (eta[0] >= 0.0) & (eta[-1] <= 1.0),
        "eta_strictly_increasing": xp.all(xp.diff(eta) > 0.0),
        "xi_in_bounds": (xi[0] >= 0.0) & (xi[-1] <= 1.0),
        "xi_strictly_increasing": xp.all(xp.diff(xi) > 0.0),
    }


def assert_geometry_valid(layout: SectionLayout, *, min_chord_ratio: float = 1e-4) -> None:
    """Host-side validation that raises with the failed geometry checks."""
    _check_shapes(layout)
    checks = geometry_validity(layout, min_chord_ratio=min_chord_ratio, xp=np)
    failed = [name for name, passed in checks.items() if not bool(np.asarray(passed))]
    if failed:
        raise ValueError("invalid section layout: " + ", ".join(failed))
