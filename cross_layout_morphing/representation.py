"""Canonical section representation and differentiable layout interpolation."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np

def _array_module(*values: Any):
    for value in values:
        if type(value).__module__.startswith(("jax", "jaxlib")):
            import jax.numpy as jnp
            return jnp
    return np

@dataclass(frozen=True)
class SectionLayout:
    """Fixed-size spanwise lifting-surface description."""
    eta: Any
    chord_ratio: Any
    sweep_le: Any
    dihedral: Any
    twist: Any
    camber: Any
    thickness_ratio: Any
    span: Any
    root_chord: Any
    symmetric: bool = False
    vertical: bool = False

    @property
    def n_sections(self) -> int:
        return int(self.eta.shape[0])

def _value(obj, name, default=0.0):
    value = getattr(obj, name, default)
    return default if value is None else float(value)

def canonicalize_wing(wing: Any, n_sections: int = 33) -> SectionLayout:
    """Resample an RCAIDE wing's segments onto a uniform grid (NumPy preprocessing)."""
    if n_sections < 2:
        raise ValueError("n_sections must be at least 2")
    segments = list(wing.segments)
    if len(segments) < 2:
        raise ValueError("A wing requires at least two spanwise segments")
    source_eta = np.asarray([_value(s, "percent_span_location") for s in segments])
    if not np.isclose(source_eta[0], 0.0) or not np.isclose(source_eta[-1], 1.0):
        raise ValueError("Wing segments must cover eta=[0, 1]")
    if np.any(np.diff(source_eta) <= 0.0):
        raise ValueError("Wing segment span fractions must be strictly increasing")
    source_chord = np.asarray([_value(s, "root_chord_percent") for s in segments])
    source_sweep = np.asarray([
        float(s.sweeps.leading_edge) if getattr(s, "sweeps", None) is not None
        and getattr(s.sweeps, "leading_edge", None) is not None else 0.0 for s in segments
    ])
    source_dihedral = np.asarray([_value(s, "dihedral_outboard") for s in segments])
    source_twist = np.asarray([_value(s, "twist") for s in segments])
    source_tc = np.asarray([_value(s, "thickness_to_chord") for s in segments])
    eta = np.linspace(0.0, 1.0, n_sections)
    interp = lambda values: np.interp(eta, source_eta, values)
    return SectionLayout(
        eta=eta, chord_ratio=interp(source_chord), sweep_le=interp(source_sweep),
        dihedral=interp(source_dihedral), twist=interp(source_twist),
        camber=np.zeros(n_sections), thickness_ratio=interp(source_tc),
        span=float(wing.spans.projected), root_chord=float(wing.chords.root),
        symmetric=bool(getattr(wing, "xz_plane_symmetric", False)),
        vertical=bool(getattr(wing, "vertical", False)),
    )

def blend_layouts(layout_a: SectionLayout, layout_b: SectionLayout, weight: Any) -> SectionLayout:
    """Blend layouts; weight 0 returns A and weight 1 returns B."""
    if layout_a.n_sections != layout_b.n_sections:
        raise ValueError("Layouts must have the same number of sections")
    if layout_a.symmetric != layout_b.symmetric or layout_a.vertical != layout_b.vertical:
        raise ValueError("Layouts must share symmetry and surface orientation")
    xp = _array_module(weight, layout_a.chord_ratio, layout_b.chord_ratio)
    mix = lambda a, b: (1.0 - weight) * xp.asarray(a) + weight * xp.asarray(b)
    return SectionLayout(
        eta=xp.asarray(layout_a.eta),
        chord_ratio=mix(layout_a.chord_ratio, layout_b.chord_ratio),
        sweep_le=mix(layout_a.sweep_le, layout_b.sweep_le),
        dihedral=mix(layout_a.dihedral, layout_b.dihedral),
        twist=mix(layout_a.twist, layout_b.twist),
        camber=mix(layout_a.camber, layout_b.camber),
        thickness_ratio=mix(layout_a.thickness_ratio, layout_b.thickness_ratio),
        span=mix(layout_a.span, layout_b.span), root_chord=mix(layout_a.root_chord, layout_b.root_chord),
        symmetric=layout_a.symmetric, vertical=layout_a.vertical,
    )

def evaluate_reference_surface(layout: SectionLayout):
    """Return leading-edge and trailing-edge curves, each shaped (n_sections, 3)."""
    xp = _array_module(layout.eta, layout.span, layout.root_chord)
    eta = xp.asarray(layout.eta)
    span = layout.span * (0.5 if layout.symmetric else 1.0)
    chord = layout.root_chord * xp.asarray(layout.chord_ratio)
    y = eta * span
    x_le = y * xp.tan(xp.asarray(layout.sweep_le))
    z = y * xp.tan(xp.asarray(layout.dihedral))
    twist = xp.asarray(layout.twist)
    leading = xp.stack((x_le, y, z), axis=-1)
    trailing = xp.stack((x_le + chord * xp.cos(twist), y, z - chord * xp.sin(twist)), axis=-1)
    return leading, trailing
