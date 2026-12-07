# Geometry quality checks

## Purpose

The quality module provides host-side checks for collapsed grid edges and degenerate quadrilateral panels before a surface is passed into a VLM or other mesh consumer.

For each panel, the quadrilateral is split into two triangles. Their areas are summed to estimate the panel area. Edge-length and area tolerances are relative to the surface bounding-box diagonal, so checks scale with the geometry's length units.

## API

- surface_quality_metrics(surface): return metrics without raising.
- assert_surface_quality(surface): raise if collapsed edges or degenerate panels exist.
- aircraft_quality_metrics(aircraft): return metrics keyed by stable patch ID.
- assert_aircraft_quality(aircraft): aggregate failures across all patches.
- PatchSeam declares two parameter-space edges that should meet.
- aircraft_seam_metrics / assert_aircraft_seams_closed quantify or assert seam closure.
- morphed_aircraft_seam_metrics evaluates seam gaps at an intermediate alpha.
- morphed_aircraft_quality_metrics checks every patch at a host-side alpha.

The report includes minimum edge length, minimum panel area, counts of degenerate edges and panels, and the minimum dot product between adjacent unit panel normals. The normal-alignment metric is diagnostic only; strongly curved surfaces may legitimately have low adjacent-normal alignment.

## Patch seam checks

A seam declaration identifies the two patches and edge names (span_start,
span_end, curve_start or curve_end). The second edge may be reversed when its
curve parameterization runs in the opposite direction. Boundary curves are
resampled to a common normalized parameter before computing maximum, RMS and
mean pointwise gap. The closure tolerance is relative to the combined seam
bounding-box diagonal.

The same seam declaration can be evaluated at alpha = 0, 0.25, 0.5, 0.75 and
1.0 with morphed_aircraft_seam_metrics. This measures the seam in the actual
linearly morphed coordinates; it does not enforce closure.

## Scope and limitations

These checks are NumPy preprocessing utilities. They are not differentiable geometry constraints and should not be called from inside a JAX trace.

They do not detect non-adjacent self-intersections, establish watertightness, stitch patch boundaries, or prove aerodynamic validity. Those require additional geometric and VLM-specific checks.

## Seam tangent continuity

`compare_patch_seam_tangents` estimates the inward transverse derivative on
each side of a declared seam using a three-point, one-sided, nonuniform-grid
finite-difference stencil (falling back to two points when necessary). With
the `transverse_scale_a` and `transverse_scale_b` metadata, derivatives are
expressed in the researcher's common transverse parameter scale. A C1 join
requires the two inward derivatives to sum to zero. The report also gives
the tangent-angle error, which diagnoses G1 directional alignment separately
from derivative-magnitude matching.

This is a discrete first-derivative diagnostic at seam nodes, not a proof of
continuous C1 smoothness between nodes. Correct scale factors are essential:
the defaults assume both patches use the same normalized transverse parameter
scaling. Midpoint seam projection enforces positional closure only; it does
not enforce tangent continuity.

## Non-adjacent intersections

The triangle-based screening API is documented in
[multi_patch_intersections.md](multi_patch_intersections.md). It checks
non-adjacent triangle pairs within each patch and between patches, while
excluding contacts confined to shared mesh/seam topology. It is a camber-sheet
screen, not a full-thickness OML or solid-collision certification.


## Differentiable C1 objective term

- aircraft_seam_tangent_residuals(points, geometry, seams) returns the
  pointwise sum of inward transverse derivatives for seams marked
  c1_required=True.
- seam_tangent_penalty(...) returns a nondimensional mean-squared derivative
  mismatch using the supplied characteristic length.
- morphed_aircraft_seam_tangent_penalty(a, b, seams, alpha, ...) evaluates
  the same objective on a linearly morphed geometry.

These are array-only operations and support JAX differentiation when
xp=jax.numpy is supplied. They do not move geometry or enforce C1 continuity;
they provide an optimization penalty. Positional seam closure remains a
separate constraint and should be included independently in an objective.


## Discrete C1 projection

- project_aircraft_seam_tangents(points, geometry, seams) first closes all
  declared positional seams, then adjusts the first and second interior
  layers on both sides of each c1_required seam.
- The adjustment is the minimum Euclidean-norm correction that makes the
  three-point inward-derivative residual zero at each seam sample.
- seam_c1_constrained_morph_points(a, b, seams, alpha, ...) combines fixed-
  topology interpolation with positional and discrete C1 projection.
- seam_tangent_projection_metrics(...) reports derivative mismatch reduction
  and interior-node displacement. Positional correction is reported
  separately by seam_constraint_correction_metrics.

The projection is differentiable with JAX and rejects overlapping correction
bands or bands that would move another declared seam boundary. It enforces
the selected discrete stencil, not exact continuous C1 continuity. The
interior-node displacement and post-projection intersection report must be
reviewed before using projected geometry in aerodynamic optimization.


## Dynamic transverse scales for JAX morphs

The C1 residual, penalty, and projection APIs accept an optional
`transverse_scales` mapping from seam ID to a pair of array-namespace values
`(scale_a, scale_b)`. This overrides the static scales stored in PatchSeam
and allows the derivative comparison to remain correct when a normalized
cutoff moves with the morph parameter.

For the 737-to-BWB reference pair,
`build_737_bwb_seam_scales(metadata, alpha, xp=jax.numpy)` returns the two
centerbody/outer-wing scale pairs using the differentiable cutoff
`eta(alpha) = (1-alpha) eta_737 + alpha eta_BWB`. Pass the same mapping to
`project_aircraft_seam_tangents` and `seam_tangent_penalty`, or provide it
through MorphOptimizationProblem's `seam_scale_provider` callback. The
symmetry-plane seam remains positional-only and has no C1 scale entry.
