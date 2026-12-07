# Explicit cross-layout patch correspondence

## Purpose

The 737 and BWB reference vehicles expose different native VLM patch
organizations. A conventional 737 has separate fuselage and wing components;
the BWB reference uses one Blended_Wing_Body component whose spanwise segments
cover the centerbody and outer lifting regions.

The reference wing-surface morph uses the 737 main-wing inboard region as its
canonical centerbody patch. The separate 737 fuselage VLM lifting plane is
excluded from this morph set: it is a simplified body-lift model, not the
physical edge to which the wing should be stitched.

The correspondence module maps selected source patches and spanwise intervals
onto a canonical patch set. This is an explicit research hypothesis supplied
by the caller, not an automatic topology matcher.

## API

- PatchSource identifies one source patch, an optional normalized span
  interval, and optional span/curve orientation reversals.
- PatchCorrespondence defines a canonical patch ID and role, one source
  selection for each endpoint aircraft, and fixed n_span/n_curve resolutions.
- build_corresponding_aircraft_pair extracts the selected intervals, applies
  orientation changes, resamples both surfaces to the same grids, and returns
  two compatible AircraftGeometry objects.

The canonical role and parent metadata are specified by the correspondence,
because the source component roles may differ while representing the same
canonical lifting-surface region.

## Corrected 737-to-BWB mapping

The source patch IDs below are produced by rcaide_vehicle_to_vlm_geometry.
The 737 cut is derived from fuselage half-width and main-wing semi-span:

    eta_737 = (0.5 * fuselage_737.width) / (0.5 * wing_737.spans.projected)

The BWB source surfaces are split at the selected native segment (Cabin_Wall
by default) before correspondence construction.

    correspondences = {
        "centerbody": PatchCorrespondence(
            patch_id="centerbody",
            role="centerbody",
            source_a=PatchSource(
                "wing:main_wing:positive",
                span_interval=(0.0, eta_737),
            ),
            source_b=PatchSource("bwb_centerbody:main_wing:positive"),
            n_span=16,
            n_curve=12,
        ),
        "outer_wing": PatchCorrespondence(
            patch_id="outer_wing",
            role="wing",
            source_a=PatchSource(
                "wing:main_wing:positive",
                span_interval=(eta_737, 1.0),
            ),
            source_b=PatchSource("bwb_outer_wing:main_wing:positive"),
            n_span=24,
            n_curve=12,
        ),
    }

The negative-side mappings follow the same pattern. The 737 centerbody and
outer-wing patches are slices of one main-wing surface, so their shared source
edge is the same curve. The BWB centerbody and outer-wing patches are likewise
split from one BWB VLM camber surface.

This is a wing/centerbody VLM camber-surface mapping, not a full-aircraft OML
mapping. The conventional 737 fuselage remains a separate body-lift component
and must be accounted for separately in a full-aircraft aerodynamic study.

## JAX boundary

All slicing, orientation changes, and resampling occur before the JAX trace.
The resulting endpoint AircraftGeometry objects have fixed patch IDs, roles,
parameter grids and array shapes. morph_aircraft_points can then be called
inside a JAX objective using xp=jax.numpy.

## Validation still required

- Confirm the source intervals correspond to meaningful physical regions.
- Check patch boundary positions and local orientations at both endpoints.
- Check non-adjacent overlap and self-intersection at intermediate alpha.
- Validate full-thickness OML continuity; VLM camber-line closure is not OML
  watertightness.
- Validate endpoint and intermediate VLM coefficients against native RCAIDE.

The correspondence builder guarantees compatible array topology, not
physical validity or aerodynamic equivalence.
