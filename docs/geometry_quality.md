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
- surface_self_intersection_metrics checks non-adjacent panel pairs within one surface.
- aircraft_self_intersection_metrics and morphed_aircraft_self_intersection_metrics report each patch at an endpoint or morph fraction.
- assert_no_surface_self_intersections / assert_no_aircraft_self_intersections provide validation gates.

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

## First-derivative seam continuity (C1)

- aircraft_seam_continuity_metrics reports along-seam and cross-seam derivative
  mismatches; assert_aircraft_seams_c1 provides a configurable screening gate.
- aircraft_seam_continuity_residuals returns array-valued residuals, and
  seam_continuity_penalty is differentiable when supplied with jax.numpy.
- morphed_aircraft_seam_continuity_metrics evaluates the derivative match at a
  host-side intermediate morph fraction.

The along-seam derivative is taken with respect to the common normalized seam
parameter. The cross-seam derivative is oriented from patch A toward the seam
and then from the seam into patch B. PatchSeam.transverse_scale_a/b specify the
physical length represented by one unit of each patch's normalized transverse
parameter; derivatives are divided by these scales before comparison. The
default scale of 1.0 is appropriate only when both local parameters use the
same physical scale. Set PatchSeam.c1_required=False for topology-only
contacts such as a symmetry plane: those seams remain available to C0 closure
and cross-patch intersection exemptions but are excluded from physical C1 join
diagnostics. Calibrate the scales from the parameterization rather than
assuming that matching tangent directions alone establishes C1.

The tangent projection changes the first interior sample adjacent to each
C1-required seam; it is not a global fairing method. It rejects overlapping
interior correction rows so its result does not depend on seam ordering.
Always re-run panel-quality, self-intersection, cross-patch, and aerodynamic
checks after applying it.

The C1 gate also requires C0 positional closure using a separate, much
tighter position-relative tolerance (default 1e-8). The default 5% relative
derivative mismatch is a screening threshold, not a universal geometric or
aerodynamic acceptance criterion. Use mesh-refinement and scale-sensitivity
studies before setting a research acceptance threshold.

## Cross-patch intersection checks

- cross_patch_intersection_metrics checks one unordered pair of distinct
  patches.
- aircraft_cross_patch_intersection_metrics checks every pair.
- morphed_aircraft_cross_patch_intersection_metrics evaluates a morph fraction.
- assert_no_cross_patch_intersections and
  assert_no_morphed_aircraft_cross_patch_intersections provide validation gates.

The triangle intersection classifier distinguishes point, segment, and
coplanar-area contact. A contact is exempted only when it lies on a seam
explicitly declared by PatchSeam. Coplanar area overlap is never exempted.
Patch pairs without a seam declaration treat even a point/edge touch as an
intersection. This makes seam declarations part of the geometric topology
contract; missing legitimate adjacencies must be declared explicitly.


## Non-adjacent panel intersection checks

Each structured quadrilateral is split into two triangles. A bounding-box
broad phase selects candidate panel pairs, followed by a 3-D separating-axis
test that also handles coplanar triangle pairs. Panels sharing a grid node are
excluded because their contact is part of the mesh topology. The report gives
zero-based (span-panel, curve-panel) indices for intersecting panel pairs;
the number of reported pairs can be capped without changing the total count.

The check is a host-side NumPy operation with quadratic worst-case panel-pair
scaling. It is intended for validation meshes and must not be called inside a
JAX trace. Aircraft-level self-intersection helpers test each patch independently;
cross-patch helpers test distinct patch pairs and exempt only explicitly
declared seam contacts.

## Scope and limitations

These checks are NumPy preprocessing utilities. They are not differentiable geometry constraints and should not be called from inside a JAX trace.

The intersection checks operate on the supplied triangulated SectionedSurface
camber/lifting-plane meshes. They do not establish watertightness, stitch
patch boundaries, certify full-thickness outer-mold-line (OML) skins, or prove
aerodynamic validity. The C1 diagnostic is parameterization-dependent and
must be interpreted with its transverse scales and discretization in mind.
