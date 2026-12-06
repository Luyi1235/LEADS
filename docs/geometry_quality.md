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
- The same report includes oriented tangent-plane G1 diagnostics through
  is_g1, maximum_tangent_plane_angle_deg, and
  degenerate_tangent_sample_count. The default G1 screening angle is 2 degrees.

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

C1 compares the parameterized first-derivative vectors and is stricter than
G1. G1 compares the tangent planes and is useful when the parameter speeds
differ but the surface directions agree. Degenerate tangent bases are reported
separately and cannot pass the G1 gate.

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


## Endpoint-preserving distributed fairing

`geometry.fairing.fair_aircraft_seam_tangents` spreads the derivative
correction over a compact transverse band rather than just one interior
row. Its profile is proportional to d*(1-d/w)^3 for 0 < d < w
and zero outside, normalized by the actual discrete boundary stencil.
Full strength matches the sampled derivatives; fractional strength
reduces their difference proportionally. It does not enforce C0 closure.
The band must cover at least two interior samples and may not move nodes
on any declared seam; only one C1-required seam per patch is supported.

`endpoint_preserving_faired_morph_points` uses the strength envelope
16*alpha^2*(1-alpha)^2, preserving endpoint coordinates and the morph
derivative at both endpoints. It requires closed endpoint seams. This is
a tradeoff: a non-C1 endpoint cannot be preserved and simultaneously
made C1. The C1 mismatch is targeted to zero at alpha=0.5, not claimed
to vanish for every intermediate alpha. Default width 0.35 is a
provisional fraction of each local parameter interval, not a calibrated
physical blend length.

The native VLM validation script compares raw, local C1-projected and
endpoint-preserving faired variants using identical flight conditions.
It checks panel quality, seam closure and both intersection types before
solving. Each variant reports its own reference area and span, CL*S and
CDi*S (lift and induced drag divided by dynamic pressure) alongside the
coefficients. The original endpoints are preserved only by the raw and
endpoint-preserving variants. The discrete C1 mismatch is not a
tangent-plane G1 or full-thickness OML certification.


## G1 tangent-plane screening

The seam continuity report now includes is_g1, maximum_tangent_plane_angle_deg,
degenerate_tangent_sample_count and g1_angle_tolerance_deg. Normals are
formed from the aligned along-seam and oriented transverse derivatives.
An in-plane shear or change of parameter speed may violate C1 while
retaining the same tangent plane (G1). Oppositely oriented normals are not
treated as a valid smooth join. A degenerate tangent basis fails the G1
and C1 screening gates. The default 2-degree G1 threshold is provisional;
this is a finite-grid diagnostic, not a continuous-surface certificate.

Native VLM run 33 verified all 15 linear/local C1/faired cases before G1
was added. The endpoint-preserving candidate exactly matched the raw
endpoint coordinates and coefficients; at alpha=0.5 its maximum movement
was 0.3954 m versus 0.2140 m for local projection. Distributed support does
not necessarily minimize maximum displacement or area change. Width and
strength should be calibrated against geometry fidelity, G1, and
aerodynamic sensitivity rather than C1 alone.
