# Geometry quality checks

## Purpose

The quality module provides host-side checks for collapsed grid edges and degenerate quadrilateral panels before a surface is passed into a VLM or other mesh consumer.

For each panel, the quadrilateral is split into two triangles. Their areas are summed to estimate the panel area. Edge-length and area tolerances are relative to the surface bounding-box diagonal, so checks scale with the geometry's length units.

## API

- surface_quality_metrics(surface): return metrics without raising.
- assert_surface_quality(surface): raise if collapsed edges or degenerate panels exist.
- aircraft_quality_metrics(aircraft): return metrics keyed by stable patch ID.
- assert_aircraft_quality(aircraft): aggregate failures across all patches.

The report includes minimum edge length, minimum panel area, counts of degenerate edges and panels, and the minimum dot product between adjacent unit panel normals. The normal-alignment metric is diagnostic only; strongly curved surfaces may legitimately have low adjacent-normal alignment.

## Scope and limitations

These checks are NumPy preprocessing utilities. They are not differentiable geometry constraints and should not be called from inside a JAX trace.

They do not detect non-adjacent self-intersections, establish watertightness, stitch patch boundaries, or prove aerodynamic validity. Those require additional geometric and VLM-specific checks.
