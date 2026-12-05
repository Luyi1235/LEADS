# Explicit cross-layout patch correspondence

## Purpose

The 737 and BWB reference vehicles expose different native VLM patch organizations. A conventional 737 has separate fuselage and wing components; the BWB reference uses a Blended_Wing_Body component whose spanwise segments cover the centerbody and outer lifting regions.

The correspondence module maps selected source patches and spanwise intervals onto a canonical patch set. This is an explicit research hypothesis supplied by the caller, not an automatic topology matcher.

## API

- PatchSource identifies one source patch, an optional normalized span interval, and optional span/curve orientation reversals.
- PatchCorrespondence defines a canonical patch ID and role, one source selection for each endpoint aircraft, and fixed n_span/n_curve resolutions.
- build_corresponding_aircraft_pair extracts the selected intervals, applies orientation changes, resamples both surfaces to the same grids, and returns two compatible AircraftGeometry objects.

The canonical role and parent metadata are specified by the correspondence, because the source component roles may legitimately differ (for example, a conventional fuselage VLM lifting plane may be paired with the BWB centerbody region).

## Illustrative 737-to-BWB mapping

The following is a structural example, not a validated 737/BWB partition:

    correspondences = {
        "centerbody": PatchCorrespondence(
            patch_id="centerbody",
            role="centerbody",
            source_a=PatchSource("fuselage:fuselage:positive"),
            source_b=PatchSource(
                "wing:main_wing:positive",
                span_interval=(0.0, 0.22),
            ),
            n_span=16,
            n_curve=12,
        ),
        "outer_wing": PatchCorrespondence(
            patch_id="outer_wing",
            role="wing",
            source_a=PatchSource(
                "wing:main_wing:positive",
                span_interval=(0.10, 1.0),
            ),
            source_b=PatchSource(
                "wing:main_wing:positive",
                span_interval=(0.22, 1.0),
            ),
            n_span=24,
            n_curve=12,
        ),
    }

The cut locations above are illustrative only. Actual boundaries must be derived from the selected vehicle geometry, checked for overlap and gaps, and justified physically. The 737 fuselage VLM surface is a simplified lifting plane, so pairing it to the BWB centerbody camber-line region is an aerodynamic correspondence hypothesis rather than a full-body surface match.

## JAX boundary

All slicing, orientation changes, and resampling occur before the JAX trace. The resulting endpoint AircraftGeometry objects have fixed patch IDs, roles, parameter grids and array shapes. morph_aircraft_points can then be called inside a JAX objective using xp=jax.numpy.

## Validation still required

- Confirm the source intervals correspond to meaningful physical regions.
- Check patch boundary positions and local orientations at each endpoint.
- Add seam constraints so neighboring patches remain compatible during morphing.
- Check self-intersections and panel degeneracy at intermediate alpha values.
- Validate endpoint and intermediate VLM coefficients against native RCAIDE results.

The correspondence builder guarantees compatible array topology, not physical validity or aerodynamic equivalence.
