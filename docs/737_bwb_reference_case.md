# Provisional RCAIDE 737-to-BWB wing-surface reference pair

## Source-derived partition values

The pinned RCAIDE example files provide two useful geometric cut references:

- 737 fuselage width = 3.76 m.
- 737 main-wing projected span = 35.8 m, with xz-plane symmetry.
- BWB main-wing projected span = 48.37 m.
- BWB Cabin_Wall segment percent_span_location = approximately 0.224933.

The provisional 737 wing cut is calculated as fuselage half-width divided by
737 wing semi-span:

    eta_737 = (0.5 * fuselage.width) / (0.5 * wing.spans.projected)

The BWB cut is read directly from the selected BWB wing segment's
percent_span_location. The default segment is Cabin_Wall; Fuel_Wall can be
selected instead. The vehicle importer splits each BWB half-wing VLM surface
at this exact segment before building the canonical correspondence.

These values are derived from the pinned VnV reference setup. They are not
proof that the selected centerbody/outer-wing correspondence is a validated
physical outer-mold-line morph.

## Corrected provisional mapping

The canonical morph set contains four patches: positive/negative centerbody
and positive/negative outer wing.

- 737 centerbody: the inboard main-wing VLM region from the centerline to the
  fuselage half-width cutoff.
- 737 outer wing: the main-wing VLM region outboard of the fuselage half-width.
- BWB centerbody: the inboard Blended_Wing_Body VLM region from the root to
  the selected Cabin_Wall (or Fuel_Wall) segment.
- BWB outer wing: the BWB VLM region outboard of that selected segment.

The 737 centerbody and outer-wing patches are now sliced from the same native
main-wing camber surface. Their shared boundary is therefore a common source
curve rather than an attempted join between the 737 fuselage lifting plane
and the wing. The BWB centerbody and outer-wing patches are likewise split
from one BWB VLM camber surface.

The 737 fuselage VLM lifting plane is deliberately excluded from this
canonical wing-surface morph. It is a separate simplified body-lift model,
not the physical surface edge to which the wing root should be stitched.
The fuselage width is used only to locate the inboard/outboard wing cut.

This is a wing/centerbody VLM camber-surface correspondence. It is not a
full-aircraft OML morph, does not deform the conventional 737 fuselage, and
does not by itself establish complete-aircraft aerodynamic equivalence.

## Run on a machine with RCAIDE installed

    git submodule update --init --recursive
    python -m pip install -e upstream/RCAIDE_LEADS
    python -m pip install -e ".[test,jax]"
    python scripts/prepare_737_bwb_morph_pair.py
    python scripts/prepare_737_bwb_morph_pair.py --body-cutoff-tag Fuel_Wall

The script prints derived cutoffs, patch IDs, point-array shapes and
coordinate bounds, endpoint seam gaps and correction magnitudes, plus
per-patch quality and seam metrics at alpha = 0, 0.25, 0.5, 0.75 and 1.0.
It also reports endpoint C1/G1 tangent mismatch using cutoff-aware transverse
scales, and triangle-level self/cross-patch intersection screening at both
endpoints and each intermediate morph state.
The source-edge seam gaps should be at numerical zero before any midpoint
projection is applied. C1 reports are diagnostics; a failing result is not
silently repaired. Intersection counts refer to triangulated VLM camber sheets
and require geometric inspection. The script does not run the aerodynamic
solver or write an optimized geometry.

## Important limitations

A closed VLM camber-line seam is necessary but not sufficient for a physical
aircraft morph. The selected regions still require checks for overlap,
local orientation, surface normal consistency, full-thickness OML continuity,
and endpoint/intermediate aerodynamic coefficients. The new intersection
screen detects triangle crossings and coplanar overlap in the current camber
patches, but it is not a solid collision or watertightness proof.

The 737 fuselage lifting-plane model remains separate and must be included
explicitly in any full-aircraft aerodynamic comparison where its body-lift
contribution is required. The current wing-surface reference pair does not
silently substitute that simplified plane for a physical centerbody skin.


## Cutoff-aware seam tangent checks

The reference seam helper uses the normalized source-span cutoff to scale
inward derivatives. For an inboard interval [0, eta], the local span derivative
is multiplied by 1/eta; for the outboard interval [eta, 1], it is multiplied
by 1/(1-eta). This compares both patch derivatives in the same full-wing
normalized span coordinate. The helper supports 737, BWB, and interpolated
morph cutoffs.

The derivative estimate uses a three-point one-sided stencil. This reduces
resolution bias when centerbody and outer-wing patches have different station
counts, but remains a discrete diagnostic of the VLM camber sheet. It does not
enforce tangent continuity or establish full OML C1 continuity.
