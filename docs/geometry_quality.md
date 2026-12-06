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

## Non-adjacent panel intersection checks

Each structured quadrilateral is split into two triangles. A bounding-box
broad phase selects candidate panel pairs, followed by a 3-D separating-axis
test that also handles coplanar triangle pairs. Panels sharing a grid node are
excluded because their contact is part of the mesh topology. The report gives
zero-based (span-panel, curve-panel) indices for intersecting panel pairs;
the number of reported pairs can be capped without changing the total count.

The check is a host-side NumPy operation with quadratic worst-case panel-pair
scaling. It is intended for validation meshes and must not be called inside a
JAX trace. Aircraft-level helpers test each patch independently; they do not
test intersections between different patches.

## Scope and limitations

These checks are NumPy preprocessing utilities. They are not differentiable geometry constraints and should not be called from inside a JAX trace.

The new intersection check detects non-adjacent panel intersections within
each supplied SectionedSurface. It does not establish watertightness, stitch
patch boundaries, detect intersections between distinct patches, or prove
aerodynamic validity. In particular, the current RCAIDE adapters supply VLM
camber/lifting-plane surfaces rather than full-thickness outer-mold-line (OML)
skins, so this check is not an OML self-intersection certification.
