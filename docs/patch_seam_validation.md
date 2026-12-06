# Patch seam validation

## Purpose

Compatible array shapes are necessary for fixed-topology morphing, but they do
not guarantee that adjacent physical patches meet. This module adds an
explicit seam declaration and a host-side numerical report for each declared
pair of patch edges.

## Declare the two edges

    from cross_layout_morphing.geometry.quality import (
        PatchSeam,
        aircraft_seam_metrics,
        morphed_aircraft_seam_metrics,
    )

    seams = {
        "centerbody_outer_wing_positive": PatchSeam(
            seam_id="centerbody_outer_wing_positive",
            patch_a="centerbody:positive",
            edge_a="span_end",
            patch_b="outer_wing:positive",
            edge_b="span_start",
        ),
    }

Valid edge names are span_start, span_end, curve_start and curve_end.
Set reverse_b=True when the second edge has the opposite parameter direction.
The two edges are resampled to a common normalized coordinate before their
pointwise distance is measured.

## Evaluate endpoint and intermediate seams

    endpoint_737 = aircraft_seam_metrics(aligned_737, seams)
    endpoint_bwb = aircraft_seam_metrics(aligned_bwb, seams)
    middle = morphed_aircraft_seam_metrics(
        aligned_737, aligned_bwb, seams, alpha=0.5
    )

Each report includes maximum, RMS and mean gap, sample count, a scale-relative
tolerance and an is_closed flag. The intermediate evaluator interpolates the
two endpoint boundary curves using the same alpha as the geometry morph.

The reference preparation script now evaluates patch degeneracy and seam
gaps at alpha = 0, 0.25, 0.5, 0.75 and 1.0.

## Interpretation

The metrics diagnose the current mapping; they do not repair it. A nonzero
endpoint seam remains nonzero unless the geometry mapping or morphing method
is changed. These checks also do not detect non-adjacent self-intersections,
overlap between non-neighboring patches, watertightness or aerodynamic
equivalence. Those remain separate validation gates.


## Seam-constrained morphing

Use the projection kernel after linear interpolation when the declared
boundary grids match:

    from cross_layout_morphing.geometry.constraints import (
        seam_constrained_morph_points,
        seam_constraint_correction_metrics,
    )

    correction_737 = seam_constraint_correction_metrics(aligned_737, seams)
    correction_bwb = seam_constraint_correction_metrics(aligned_bwb, seams)
    points = seam_constrained_morph_points(
        aligned_737, aligned_bwb, seams, alpha=0.5
    )

The kernel projects corresponding edge nodes to their arithmetic midpoint.
It is an equal-weight least-squares projection for each independent pair of
boundary nodes. The point-array operation is compatible with JAX when called
with xp=jax.numpy; seam metadata and parameter-grid checks remain host-side.

The constrained edge grids must match node-for-node after applying
reverse_b. This is intentionally stricter than the diagnostic seam metric,
which can compare differently sampled edges by interpolation. Resample the
adjacent patches to a shared boundary grid before applying the projection.
Constraints whose boundary node sets overlap (including a shared patch
corner) are rejected to avoid order-dependent updates.

### Endpoint geometry tradeoff

If an endpoint seam is open, the projection also moves its boundary nodes at
alpha=0 or alpha=1. For a gap vector d at a node, the two sides each move by
d/2 toward their midpoint. seam_constraint_correction_metrics reports the
maximum and RMS gap before projection and the corresponding maximum/RMS
point correction for each endpoint.

Exact endpoint preservation and exact seam closure can both hold only when
the input endpoint seams are already closed. If preserving the original
reference aircraft is mandatory, close or trim the source geometry first;
do not silently treat the projected endpoint as the untouched reference.
The projection does not guarantee tangent continuity, watertight physical
surfaces, non-self-intersection, or aerodynamic equivalence.
