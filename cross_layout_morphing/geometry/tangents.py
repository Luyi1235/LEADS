"""First-derivative compatibility checks for declared patch seams."""
from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass
import numpy as np
from .aircraft import AircraftGeometry
from .quality import PatchSeam, _validate_seam_tolerance

@dataclass(frozen=True)
class SeamTangentMetrics:
    """C1/G1 diagnostics based on inward transverse finite differences."""
    is_c1_compatible: bool
    sample_count: int
    maximum_derivative_mismatch: float
    rms_derivative_mismatch: float
    maximum_relative_mismatch: float
    maximum_tangent_angle_error_degrees: float

def _inward_derivative(surface, edge, scale):
    if edge == "span_start":
        delta = surface.span_eta[1] - surface.span_eta[0]
        values = (surface.points[1] - surface.points[0]) / delta
        parameter = surface.curve_eta
    elif edge == "span_end":
        delta = surface.span_eta[-1] - surface.span_eta[-2]
        values = (surface.points[-2] - surface.points[-1]) / delta
        parameter = surface.curve_eta
    elif edge == "curve_start":
        delta = surface.curve_eta[1] - surface.curve_eta[0]
        values = (surface.points[:, 1] - surface.points[:, 0]) / delta
        parameter = surface.span_eta
    elif edge == "curve_end":
        delta = surface.curve_eta[-1] - surface.curve_eta[-2]
        values = (surface.points[:, -2] - surface.points[:, -1]) / delta
        parameter = surface.span_eta
    else:
        raise ValueError("Invalid seam edge.")
    return parameter, float(scale) * values

def compare_patch_seam_tangents(aircraft: AircraftGeometry, seam: PatchSeam, *, relative_tolerance: float = 1.0e-6) -> SeamTangentMetrics:
    """Compare inward derivatives; their sum must vanish for C1 matching.

    transverse_scale_a/b map each patch normalized transverse coordinate to
    a shared parameter scale. This is a discrete first-derivative test, not
    a proof of smoothness between mesh nodes.
    """
    tolerance = _validate_seam_tolerance(relative_tolerance)
    if seam.patch_a not in aircraft.patches or seam.patch_b not in aircraft.patches:
        raise KeyError(f"Seam {seam.seam_id!r} references a missing patch.")
    sa = aircraft.patches[seam.patch_a].surface
    sb = aircraft.patches[seam.patch_b].surface
    pa, da = _inward_derivative(sa, seam.edge_a, seam.transverse_scale_a)
    pb, db = _inward_derivative(sb, seam.edge_b, seam.transverse_scale_b)
    if seam.reverse_b:
        pb, db = 1.0 - pb[::-1], db[::-1]
    if pa.shape != pb.shape or not np.allclose(pa, pb, rtol=0.0, atol=1.0e-10):
        raise ValueError("Tangent comparison requires matching normalized seam grids; resample patches first.")
    mismatch = np.linalg.norm(da + db, axis=1)
    ma, mb = np.linalg.norm(da, axis=1), np.linalg.norm(db, axis=1)
    reference = 0.5 * (ma + mb)
    relative = np.divide(mismatch, reference, out=np.full_like(mismatch, np.inf), where=reference > np.finfo(float).tiny)
    cosine = np.divide(np.sum(da * db, axis=1), ma * mb, out=np.ones_like(ma), where=(ma * mb) > np.finfo(float).tiny)
    angle = np.degrees(np.arccos(np.clip(-cosine, -1.0, 1.0)))
    return SeamTangentMetrics(
        is_c1_compatible=bool(np.max(relative) <= tolerance),
        sample_count=int(mismatch.size),
        maximum_derivative_mismatch=float(np.max(mismatch)),
        rms_derivative_mismatch=float(np.sqrt(np.mean(mismatch ** 2))),
        maximum_relative_mismatch=float(np.max(relative)),
        maximum_tangent_angle_error_degrees=float(np.max(angle)),
    )

def aircraft_seam_tangent_metrics(aircraft: AircraftGeometry, seams: Mapping[str, PatchSeam], *, relative_tolerance: float = 1.0e-6) -> dict[str, SeamTangentMetrics]:
    """Return tangent diagnostics keyed by seam ID."""
    if not isinstance(seams, Mapping) or not seams:
        raise ValueError("seams must be a non-empty mapping.")
    report = {}
    for seam_id in sorted(seams):
        seam = seams[seam_id]
        if seam_id != seam.seam_id:
            raise ValueError("Seam mapping key does not match seam ID.")
        report[seam_id] = compare_patch_seam_tangents(aircraft, seam, relative_tolerance=relative_tolerance)
    return report

def assert_aircraft_seam_tangents_compatible(aircraft: AircraftGeometry, seams: Mapping[str, PatchSeam], *, relative_tolerance: float = 1.0e-6) -> dict[str, SeamTangentMetrics]:
    """Raise when any seam marked c1_required fails the derivative test."""
    report = aircraft_seam_tangent_metrics(aircraft, seams, relative_tolerance=relative_tolerance)
    invalid = {key: value for key, value in report.items() if seams[key].c1_required and not value.is_c1_compatible}
    if invalid:
        details = "; ".join(f"{key}: relative mismatch={value.maximum_relative_mismatch:.6e}, angle error={value.maximum_tangent_angle_error_degrees:.6g} deg" for key, value in invalid.items())
        raise ValueError(f"C1-incompatible patch seams: {details}.")
    return report
