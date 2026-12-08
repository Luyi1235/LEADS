# Appendage split/merge correspondence

## 737 central fin to BWB twin fins

The canonical whole-vehicle inventory keeps a fixed patch count. The 737 has
one central vertical fin, while the BWB reference has two outboard vertical
fins. Treating these as unrelated birth/death patches leaves their intermediate
geometry dependent on copied, stationary proxies.

The new SplitMergeSurfaceCorrespondence declares the relation:

- source patch: central_fin:positive
- target patches: twin_fin:positive, twin_fin:negative

For each twin fin, the source central fin is resampled onto the target fin's
normalized span/curve grid, transformed from the source root-local frame into
the target root-local frame, and scaled to the target chord/span extents. This
creates a noncollapsed source continuation proxy at each target fin location.

In the reverse direction, each target twin fin is mapped into the source
central-fin frame and scaled to the central-fin extents. The mapped surfaces
are blended (equal weights by default) to create the central fin's target
continuation proxy.

The patch lifecycle remains separate from geometry coordinates: the central
fin fades out while the two twin fins fade in. Native endpoint recovery still
selects only the active patches and preserves the original RCAIDE component
metadata and VLM discretization.

## Numerical safeguards

- Both directions resample to the reference patch's fixed parameter grid.
- Root leading edge, chord axis and span axis are aligned before morphing.
- Chord and span extents are matched; normal displacement uses the chord scale.
- Merge weights must be finite, non-negative and have positive sum.
- Surface-quality checks reject collapsed edges and panels at source, midpoint
  and target samples.
- The mapping is host-side preprocessing; the subsequent point interpolation
  and patch activation remain JAX differentiable.

## Scope and limitations

This is a geometric split/merge correspondence for continuation surfaces. It
does not model structural load transfer, fin attachment brackets, control
linkages, local stress, or aeroelastic effects. The BWB horizontal-tail
disappearance and its integration into the centerbody/wing-body remain a
separate topology problem. The new mapping should not be interpreted as a
validated structural design.
