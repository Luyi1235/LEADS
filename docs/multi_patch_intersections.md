# Multi-patch surface intersection screening

## Scope

The intersection module checks the triangulated surfaces represented by
SectionedSurface patches. It detects non-adjacent self-intersections within a
patch and intersections between distinct patches. Each quadrilateral is split
using the same diagonal as the panel-quality calculations.

The detector is a geometry screening tool for VLM camber sheets. It does not
test a closed solid, infer inside/outside, certify watertightness, or validate
a full-thickness outer-mold-line (OML) model.

## Algorithm

1. Build triangle records with source patch, cell, and local triangle IDs.
2. Use axis-aligned bounding boxes and an x-axis sweep to generate candidate
   pairs without evaluating every triangle pair.
3. Test non-coplanar candidates by segment/triangle plane intersections.
4. Project coplanar candidates to their dominant plane and clip one triangle
   against the other; positive-area overlap is reported separately.
5. Exclude contacts confined to a shared mesh vertex/edge. Declared PatchSeam
   pairs are treated as shared topological nodes only where corresponding
   boundary coordinates agree within the geometric tolerance.

By default, isolated point touches and zero-area edge contacts are not counted.
Set include_touching=True to include non-topological contacts. Degenerate
triangles are skipped and counted in the report.

## API

- aircraft_intersection_report(aircraft, seams=None): scan one geometry.
- morphed_aircraft_intersection_report(a, b, alpha, seams=None): scan an
  intermediate fixed-topology morph.
- AircraftIntersectionReport exposes total, same-patch, and cross-patch
  counts, broad-phase candidate/test counts, degenerate triangle count, and
  triangle-pair details.

## Tolerances and interpretation

relative_tolerance is multiplied by the aircraft bounding-box diagonal. The
resulting length tolerance is used for AABB expansion, vertex equivalence,
plane-distance checks, and contact deduplication. Coplanar overlap is reported
when its projected area exceeds the length tolerance multiplied by the local
triangle edge scale.

A reported transverse crossing or coplanar positive-area overlap is a
geometric warning requiring inspection. It does not automatically imply a
solid-aircraft collision because these inputs are open camber surfaces. A
zero intersection count is also not proof of no collision: the input mesh
resolution, triangulation, and tolerance affect what can be detected.

For physical OML validation, the next extension must import upper/lower skins,
leading/trailing-edge closures, fuselage-body surfaces, and thickness
information, then check both surface intersection and solid containment.
