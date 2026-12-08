"""Fixed-topology section geometry and differentiable cross-layout morphing.

The representation is deliberately independent of RCAIDE so it can be tested
without importing the upstream aircraft-design package.  Spanwise coordinates
are normalized to [0, 1]; lengths use metres and angles use radians.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np


class SectionGeometry(NamedTuple):
    """Section properties sampled from root (eta=0) to tip (eta=1).

    ``leading_edge_z`` is the displacement normal to the span/chord plane:
    vertical displacement for a horizontal wing and lateral displacement for
    a vertical surface.  This convention lets the RCAIDE adapter handle both
    orientations without changing array shapes.
    """

    eta: Any
    leading_edge_x: Any
    leading_edge_z: Any
    chord: Any
    twist: Any
    thickness_to_chord: Any


class WingLayout(NamedTuple):
    """A section geometry plus the layout metadata needed by RCAIDE."""

    sections: SectionGeometry
    span: Any
    origin: Any
    symmetric: bool = True
    vertical: bool = False


class GeometryValidity(NamedTuple):
    """Backend-compatible geometry checks (booleans may be JAX scalars)."""

    is_valid: Any
    positive_span: Any
    ordered_eta: Any
    positive_chord: Any
    nonnegative_thickness: Any
    finite: Any
    minimum_chord: Any


def _is_jax_value(value: Any) -> bool:
    module = type(value).__module__.split(".", 1)[0]
    return module in {"jax", "jaxlib"}


def array_namespace(*values: Any):
    """Return NumPy or JAX NumPy based on the supplied values.

    JAX is imported lazily, so NumPy-only users do not need the optional
    automatic-differentiation dependency installed.
    """

    if any(_is_jax_value(value) for value in values):
        try:
            import jax.numpy as jnp
        except ImportError as exc:  # pragma: no cover - defensive error path
            raise RuntimeError("JAX values were supplied but JAX is not installed") from exc
        return jnp
    return np


def _as_1d_float(name: str, values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    return array


def make_layout(
    eta: Any,
    leading_edge_x: Any,
    chord: Any,
    *,
    leading_edge_z: Any | None = None,
    twist: Any | None = None,
    thickness_to_chord: Any | None = None,
    span: float,
    origin: Any = (0.0, 0.0, 0.0),
    symmetric: bool = True,
    vertical: bool = False,
) -> WingLayout:
    """Build and validate a section-based layout from arrays.

    All section arrays must have the same length (at least two).  ``eta`` must
    start at zero, end at one, and increase strictly.  Chord must be positive;
    thickness-to-chord must be non-negative.
    """

    eta_array = _as_1d_float("eta", eta)
    x_array = _as_1d_float("leading_edge_x", leading_edge_x)
    chord_array = _as_1d_float("chord", chord)
    count = eta_array.size
    z_array = _as_1d_float(
        "leading_edge_z", np.zeros(count) if leading_edge_z is None else leading_edge_z
    )
    twist_array = _as_1d_float("twist", np.zeros(count) if twist is None else twist)
    tc_array = _as_1d_float(
        "thickness_to_chord",
        np.zeros(count) if thickness_to_chord is None else thickness_to_chord,
    )
    origin_array = np.asarray(origin, dtype=float)

    sections = SectionGeometry(eta_array, x_array, z_array, chord_array, twist_array, tc_array)
    layout = WingLayout(
        sections=sections,
        span=float(span),
        origin=origin_array,
        symmetric=bool(symmetric),
        vertical=bool(vertical),
    )
    validate_layout(layout)
    return layout


def validate_layout(layout: WingLayout) -> WingLayout:
    """Raise ``ValueError`` if a concrete layout violates geometric invariants.

    This is an eager validation function.  Do not call it on JAX tracers from
    inside a ``jit``/``grad`` function; use :func:`geometry_validity` there.
    """

    arrays = {
        "eta": layout.sections.eta,
        "leading_edge_x": layout.sections.leading_edge_x,
        "leading_edge_z": layout.sections.leading_edge_z,
        "chord": layout.sections.chord,
        "twist": layout.sections.twist,
        "thickness_to_chord": layout.sections.thickness_to_chord,
    }
    try:
        values = {name: np.asarray(value, dtype=float) for name, value in arrays.items()}
        span = float(np.asarray(layout.span))
        origin = np.asarray(layout.origin, dtype=float)
    except Exception as exc:
        raise TypeError(
            "validate_layout is an eager check; use geometry_validity for traced JAX values"
        ) from exc

    eta = values["eta"]
    if eta.ndim != 1 or eta.size < 2:
        raise ValueError("a layout must contain at least two one-dimensional sections")
    for name, value in values.items():
        if value.shape != eta.shape:
            raise ValueError(f"{name} must have the same shape as eta")
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} contains NaN or infinite values")
    if not np.isclose(eta[0], 0.0) or not np.isclose(eta[-1], 1.0):
        raise ValueError("eta must start at 0.0 and end at 1.0")
    if np.any(np.diff(eta) <= 0.0):
        raise ValueError("eta must be strictly increasing")
    if np.any(values["chord"] <= 0.0):
        raise ValueError("all section chords must be positive")
    if np.any(values["thickness_to_chord"] < 0.0):
        raise ValueError("thickness_to_chord must be non-negative")
    if not np.isfinite(span) or span <= 0.0:
        raise ValueError("span must be a finite positive length")
    if origin.shape != (3,) or not np.all(np.isfinite(origin)):
        raise ValueError("origin must be a finite three-component vector")
    return layout


def canonicalize_layout(
    layout: WingLayout,
    n_sections: int = 9,
    *,
    eta: Any | None = None,
) -> WingLayout:
    """Resample a layout onto a common, fixed spanwise section grid.

    The default grid is uniformly spaced.  Supplying ``eta`` allows a shared
    cosine-like or user-defined grid.  Resampling is performed eagerly with
    NumPy; the resulting fixed-size arrays can subsequently be morphed with
    JAX inside a compiled function.
    """

    validate_layout(layout)
    if eta is None:
        if not isinstance(n_sections, (int, np.integer)) or n_sections < 2:
            raise ValueError("n_sections must be an integer greater than or equal to 2")
        target_eta = np.linspace(0.0, 1.0, int(n_sections))
    else:
        target_eta = _as_1d_float("eta", eta)
        if target_eta.size < 2 or not np.isclose(target_eta[0], 0.0) or not np.isclose(target_eta[-1], 1.0):
            raise ValueError("the canonical eta grid must start at 0.0 and end at 1.0")
        if np.any(np.diff(target_eta) <= 0.0):
            raise ValueError("the canonical eta grid must be strictly increasing")

    source_eta = np.asarray(layout.sections.eta, dtype=float)
    resampled = SectionGeometry(
        eta=target_eta,
        leading_edge_x=np.interp(target_eta, source_eta, layout.sections.leading_edge_x),
        leading_edge_z=np.interp(target_eta, source_eta, layout.sections.leading_edge_z),
        chord=np.interp(target_eta, source_eta, layout.sections.chord),
        twist=np.interp(target_eta, source_eta, layout.sections.twist),
        thickness_to_chord=np.interp(target_eta, source_eta, layout.sections.thickness_to_chord),
    )
    return WingLayout(resampled, layout.span, np.asarray(layout.origin, dtype=float).copy(), layout.symmetric, layout.vertical)


def _check_compatible_layouts(a: WingLayout, b: WingLayout) -> None:
    if a.symmetric != b.symmetric:
        raise ValueError("layouts must use the same symmetry convention")
    if a.vertical != b.vertical:
        raise ValueError("layouts must have the same orientation")
    eta_a = np.asarray(a.sections.eta, dtype=float)
    eta_b = np.asarray(b.sections.eta, dtype=float)
    if eta_a.shape != eta_b.shape or not np.array_equal(eta_a, eta_b):
        raise ValueError("layouts must first be canonicalized onto the same eta grid")
    if a.sections.chord.shape != b.sections.chord.shape:
        raise ValueError("layouts must have identical fixed section shapes")


def morph_layouts(
    layout_a: WingLayout,
    layout_b: WingLayout,
    weight: Any,
    *,
    smoothstep: bool = False,
) -> WingLayout:
    """Blend two canonical layouts while preserving their fixed array shapes.

    ``weight=0`` returns layout A and ``weight=1`` returns layout B.  The
    scalar weight may be a JAX tracer; all section fields and the span/origin
    are differentiable with respect to it.  ``smoothstep=True`` replaces the
    linear weight by ``w*w*(3-2*w)`` (zero slope at both endpoints).
    """

    _check_compatible_layouts(layout_a, layout_b)
    if not _is_jax_value(weight):
        scalar = np.asarray(weight)
        if scalar.ndim != 0 or not np.isfinite(scalar) or scalar < 0.0 or scalar > 1.0:
            raise ValueError("weight must be a finite scalar in [0, 1]")

    xp = array_namespace(
        weight,
        layout_a.span,
        layout_a.sections.chord,
        layout_b.sections.chord,
    )
    w = xp.asarray(weight)
    if smoothstep:
        w = w * w * (3.0 - 2.0 * w)

    def blend(a: Any, b: Any):
        return (1.0 - w) * xp.asarray(a) + w * xp.asarray(b)

    sections = SectionGeometry(
        eta=xp.asarray(layout_a.sections.eta),
        leading_edge_x=blend(layout_a.sections.leading_edge_x, layout_b.sections.leading_edge_x),
        leading_edge_z=blend(layout_a.sections.leading_edge_z, layout_b.sections.leading_edge_z),
        chord=blend(layout_a.sections.chord, layout_b.sections.chord),
        twist=blend(layout_a.sections.twist, layout_b.sections.twist),
        thickness_to_chord=blend(
            layout_a.sections.thickness_to_chord, layout_b.sections.thickness_to_chord
        ),
    )
    return WingLayout(
        sections=sections,
        span=blend(layout_a.span, layout_b.span),
        origin=blend(layout_a.origin, layout_b.origin),
        symmetric=layout_a.symmetric,
        vertical=layout_a.vertical,
    )


def geometry_validity(layout: WingLayout) -> GeometryValidity:
    """Evaluate basic geometric constraints using NumPy or JAX operations.

    The returned flags are suitable for use in a JAX objective/constraint
    function.  They are geometric checks only; they do not establish
    aerodynamic, structural, or mission-level validity.
    """

    s = layout.sections
    xp = array_namespace(layout.span, s.eta, s.leading_edge_x, s.chord)
    eta = xp.asarray(s.eta)
    chord = xp.asarray(s.chord)
    thickness = xp.asarray(s.thickness_to_chord)
    finite = (
        xp.all(xp.isfinite(eta))
        & xp.all(xp.isfinite(xp.asarray(s.leading_edge_x)))
        & xp.all(xp.isfinite(xp.asarray(s.leading_edge_z)))
        & xp.all(xp.isfinite(chord))
        & xp.all(xp.isfinite(xp.asarray(s.twist)))
        & xp.all(xp.isfinite(thickness))
        & xp.all(xp.isfinite(xp.asarray(layout.origin)))
        & xp.isfinite(xp.asarray(layout.span))
    )
    positive_span = xp.asarray(layout.span)HˆŒˆÜ™\™YÙ]HH˜[
™Y™Š]JHˆŒ
H	ˆš\ØÛÜÙJ]VÌKŒ
H	ˆš\ØÛÜÙJ]VËLWKKŒ
BˆÜÚ]]™WØÚÜ™H˜[
ÚÜ™ˆŒ
Bˆ›Û›™YØ]]™WİXÚÛ™\ÜÈH˜[
XÚÛ™\ÜÈHŒ
Bˆ\×İ˜[YHÜÚ]]™WÜÜ[ˆ	ˆÜ™\™YÙ]H	ˆÜÚ]]™WØÚÜ™	ˆ›Û›™YØ]]™WİXÚÛ™\ÜÈ	ˆš[š]Bˆ™]\›ˆÙ[ÛY]U˜[Y]Jˆ\×İ˜[YZ\×İ˜[YˆÜÚ]]™WÜÜ[\ÜÚ]]™WÜÜ[‹ˆÜ™\™YÙ]O[Ü™\™YÙ]KˆÜÚ]]™WØÚÜ™\ÜÚ]]™WØÚÜ™ˆ›Û›™YØ]]™WİXÚÛ™\ÜÏ[›Û›™YØ]]™WİXÚÛ™\ÜËˆš[š]OYš[š]KˆZ[š[][WØÚÜ™^›Z[ŠÚÜ™
Kˆ
B‚‚™Yˆ[™›Ü›WØ\™XJ^[İ]ˆÚ[™Ó^[İ]
N‚ˆˆˆ”™]\›ˆH›Ú™XİY[™›Ü›H\™XH[ˆÜ]X\™HY]™\Ë‚‚ˆ›ÜˆHŞ[[Y]šXÈ^[İ]Ü[˜\ÈH[›Ú™XİYÜ[È›ÜˆBˆ›Û‹\Ş[[Y]šXÈ^[İ]]\ÈHÜ[ˆœ›ÛH›ÛİÈ\‚ˆˆˆ‚‚ˆH\œ˜^WÛ˜[Y\ÜXÙJ^[İ]œÜ[‹^[İ]œÙXİ[ÛœË˜ÚÜ™
Bˆ]HH˜\Ø\œ˜^J^[İ]œÙXİ[ÛœË™]JBˆÚÜ™H˜\Ø\œ˜^J^[İ]œÙXİ[ÛœË˜ÚÜ™
Bˆ[YÜ˜[Hœİ[J™Y™Š]JH
ˆ
ÚÜ™Î‹LWH
ÈÚÜ™ÌN—JH
ˆJBˆ™]\›ˆ˜\Ø\œ˜^J^[İ]œÜ[ŠH
ˆ[YÜ˜[‚‚™YˆYX[—ØY\›Ù[˜[ZX×ØÚÜ™
^[İ]ˆÚ[™Ó^[İ]
N‚ˆˆˆ”™]\›ˆH^XİPPÈ›Üˆ[™X\›H[\œÛ]YÙXİ[ÛˆÚÜ™Ëˆˆˆ‚‚ˆH\œ˜^WÛ˜[Y\ÜXÙJ^[İ]œÙXİ[ÛœË™]K^[İ]œÙXİ[ÛœË˜ÚÜ™
Bˆ]HH˜\Ø\œ˜^J^[İ]œÙXİ[ÛœË™]JBˆÚÜ™H˜\Ø\œ˜^J^[İ]œÙXİ[ÛœË˜ÚÜ™
Bˆ[YÜ˜[ØÈHœİ[J™Y™Š]JH
ˆ
ÚÜ™Î‹LWH
ÈÚÜ™ÌN—JH
ˆJBˆ[YÜ˜[ØÌˆHœİ[Jˆ™Y™Š]JH
ˆ
ÚÜ™Î‹LWH
Šˆˆ
ÈÚÜ™Î‹LWH
ˆÚÜ™ÌN—H
ÈÚÜ™ÌN—H
ŠˆŠHÈËŒˆ
Bˆ™]\›ˆ[YÜ˜[ØÌˆÈ[YÜ˜[ØÂ