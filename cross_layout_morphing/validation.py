"""Host-side geometry validity diagnostics."""
import numpy as np

def validate_layout(layout, min_chord_ratio=1.0e-4):
    issues = []
    names = ("eta", "chord_ratio", "sweep_le", "dihedral", "twist", "camber", "thickness_ratio")
    arrays = {name: np.asarray(getattr(layout, name), dtype=float) for name in names}
    n = arrays["eta"].size
    if n < 2 or any(a.shape != (n,) for a in arrays.values()):
        return ["All section fields must share a one-dimensional shape with n_sections >= 2"]
    if not np.all(np.isfinite(np.concatenate(list(arrays.values())))):
        issues.append("Section fields contain NaN or infinite values")
    if not np.isclose(arrays["eta"][0], 0.0) or not np.isclose(arrays["eta"][-1], 1.0):
        issues.append("eta must start at 0 and end at 1")
    if np.any(np.diff(arrays["eta"]) <= 0.0):
        issues.append("eta must be strictly increasing")
    if np.any(arrays["chord_ratio"] <= min_chord_ratio):
        issues.append("chord ratio must remain positive and above the configured minimum")
    if np.any(arrays["thickness_ratio"] < 0.0):
        issues.append("thickness ratio cannot be negative")
    if not np.isfinite(float(layout.span)) or float(layout.span) <= 0:
        issues.append("span must be finite and positive")
    if not np.isfinite(float(layout.root_chord)) or float(layout.root_chord) <= 0:
        issues.append("root chord must be finite and positive")
    return issues

def validate_blend(layout_a, layout_b, weight):
    if not 0.0 <= float(weight) <= 1.0:
        return ["blend weight must be in [0, 1] for convex interpolation"]
    from .representation import blend_layouts
    try:
        result = blend_layouts(layout_a, layout_b, float(weight))
    except ValueError as exc:
        return [str(exc)]
    return validate_layout(result)
