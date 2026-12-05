# RCAIDE fuselage VLM adapter

## Scope

The adapter calls RCAIDE's native generate_fuseform_vortex_distribution function and converts its two node arrays into SectionedSurface objects:

- positive: the native positive-Y fuselage VLM side.
- negative: the native negative-Y fuselage VLM side.

The station parameter is normalized half-width, from fuselage centerline to one side. The curve parameter is normalized longitudinal position along the fuselage VLM panel row.

## Important representation boundary

This adapter imports the aerodynamic fuselage representation used by the pinned RCAIDE VLM routine. It does not import a full-thickness fuselage outer mold line.

The current RCAIDE fuseform generator constructs a simplified horizontal lifting plane using fuselage-level values such as total length, width, fineness and origin. Although the source also creates intermediate nose/tail curvature quantities, its emitted node arrays are the VLM lifting-plane mesh; the detailed Fuselage.segments cross-sections are not lofted into a 3-D body skin by this routine.

Therefore, do not interpret these two SectionedSurface objects as the actual fuselage surface. They are the VLM fuselage contribution and can be used to preserve the existing aerodynamic model while building a cross-layout VLM morphing workflow.

## Usage

With RCAIDE installed and a vehicle loaded:

    from cross_layout_morphing.adapters import rcaide_fuselage_to_sectioned_surfaces

    fuselage_surfaces = rcaide_fuselage_to_sectioned_surfaces(
        vehicle.fuselages.fuselage,
        n_spanwise_panels=12,
        n_chordwise_panels=8,
        cosine_spacing=True,
    )

The function returns a dictionary with positive and negative SectionedSurface entries. Both arrays are extracted directly from RCAIDE's generated VLM X, Y and Z nodes.

## Limitations

- RCAIDE must be importable and the input must be an RCAIDE Fuselage instance.
- The output is a thin lifting plane, not a full fuselage skin.
- Fuselage segment cross-section types, widths, heights and curvatures are not used to build a 3-D skin by this adapter.
- This adapter preserves the native fuseform node coordinates; it does not yet provide a separate full-body OML mesh or patch-seam constraints.
- The native fuseform generator creates both sides in one call. Its symmetry/origin handling is preserved by extracting its generated arrays directly rather than reapplying a second mirror transform.

## Next geometry task

Implement a separate segment-based fuselage outer-mold-line importer that interprets the ordered fuselage sections and their shape types. Keep it distinct from this VLM adapter so the research code does not confuse an aerodynamic lifting plane with a physical body surface.
