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
