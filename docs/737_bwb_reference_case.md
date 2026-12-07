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
python scripts/prepare_737_bwb_morph_pair.py --scan-bwb-cutoffs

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


## Native RCAIDE screening snapshot (2026-12-06)

The pinned native RCAIDE workflow completed the 737/BWB import, sectioned
lattice parity checks, reference-pair preparation, and five-point native VLM
morph run. At the current mesh resolution (16 centerbody span stations, 24
outer-wing span stations, 13 curve stations), the endpoint seam gaps were
zero to numerical precision and the midpoint seam projection corrections
were zero apart from approximately 1e-15 m roundoff on the symmetry join.

The triangle detector reported zero self- or cross-patch intersections and
zero degenerate triangles for both endpoint layouts and all tested morph
fractions (0, 0.25, 0.5, 0.75, 1.0). The detector uses the declared
centerbody/outer-wing seams and the positional-only centerbody symmetry seam
to exclude expected boundary contacts.

The C1 tangent report reveals a more important limitation:

| Reference layout/cut | Maximum relative derivative mismatch | Maximum tangent-angle error |
|---|---:|---:|
| 737, fuselage-width cutoff (eta = 0.105028) | 0.002597 | 0.149 deg |
| BWB, Cabin_Wall (eta = 0.224933) | 1.1310 | 62.209 deg |
| BWB, Fuel_Wall (eta = 0.251395) | 0.6461 | 33.019 deg |

The 737 seam is close to tangent-compatible at this discretization but does
not meet the strict 1e-6 relative C1 tolerance. Fuel_Wall improves the BWB
endpoint mismatch relative to Cabin_Wall, but neither BWB cutoff is C1
compatible. The current evidence therefore does not justify automatically
selecting either BWB cut as a smooth join. The symmetry seam is marked
c1_required=False because it represents a positional half-aircraft join, not
a required smooth wing-to-wing tangent join.

The intermediate morph also inherits a large tangent mismatch. With
Cabin_Wall, the maximum relative mismatch rises from 0.0026 at alpha=0 to
1.1310 at alpha=1. With Fuel_Wall it reaches 0.6461 at alpha=1. This confirms
that exact C0 seam closure and zero triangle intersections are not sufficient
to establish a smooth cross-layout morph.

A dimensionless, JAX-differentiable C1 seam penalty is now available through
morphed_aircraft_seam_tangent_penalty. It supplies an optimization objective
term; it does not silently move or smooth the geometry. The next engineering
decision is to evaluate additional BWB transition candidates and quantify
the geometric displacement required by any C1 transition treatment before
using it in the optimization chain.

The native VLM morph run produced finite solutions at all five fractions
using 912 panels and four wing/centerbody camber patches. It remains a
limited lifting-surface demonstration: the fuselage body-lift plane, tails,
trim, viscous drag, and full-aircraft OML are not included.


The optional --scan-bwb-cutoffs mode enumerates every interior BWB wing segment
boundary exposed by the reference vehicle and ranks candidate cuts by maximum
relative C1 tangent mismatch. Each candidate is also checked for positional
seam gap, triangle intersections, degenerate panels, and nondimensional C1
penalty. This is a screening/ranking aid, not an automatic geometry selector.


## BWB segment cutoff scan

The native scan enumerated all seven interior segment boundaries in the
pinned BWB reference wing. They are ranked below by maximum relative C1
mismatch at the BWB endpoint. The camber-area fraction is included to show
how much of the selected four-patch lifting surface is assigned to the
centerbody; it is not a physical fuselage-volume fraction.

| Candidate segment | eta | Relative C1 mismatch | Angle error | Centerbody camber-area fraction |
|---|---:|---:|---:|---:|
| fuselage_section_3 | 0.07856 | 0.04899 | 2.737 deg | 0.223 |
| wing_section_2 | 0.53894 | 0.09924 | 5.585 deg | 0.879 |
| wing_section_3 | 0.98000 | 0.44704 | 25.681 deg | 0.995 |
| fuselage_section_2 | 0.02729 | 0.51005 | 23.748 deg | 0.079 |
| fuel_wall | 0.25140 | 0.64606 | 33.019 deg | 0.616 |
| wing_section_1 | 0.44283 | 0.72893 | 40.026 deg | 0.833 |
| cabin_wall | 0.22493 | 1.13102 | 62.209 deg | 0.568 |

The fuselage_section_3 cut is the best geometric candidate in this scan. Its
intermediate morph has maximum relative tangent mismatch 0.08225 at alpha=0.5
and maximum angle error 3.072 deg. It also has zero reported triangle
intersections and zero degenerate triangles at all five sampled fractions.
However, the candidate's centerbody camber-area fraction is only 0.223, and
the scan does not establish that this segment is the correct physical
centerbody boundary. The wing_section_2 candidate has a lower C1 mismatch
than Cabin_Wall too, but assigns 87.9% of the camber area to the centerbody,
which may not represent the intended aircraft partition.

Therefore the ranking must be interpreted jointly with component semantics,
fuselage/body extent, reference-area allocation, and aerodynamic results.
The workflow now runs a separate native VLM morph sequence for
fuselage_section_3; that solver result is still a wing/centerbody-only
comparison, not a whole-aircraft validation.


## Native C1 projection and aerodynamic sensitivity

The native preparation workflow now applies the minimum-displacement C1
projection at each morph fraction and reports both the pre/post derivative
residual and the interior-node correction. For the fuselage_section_3
candidate, the maximum correction over the five morph states is 0.00757 m
(at alpha=0.5). The post-projection relative tangent mismatch is at numerical
roundoff (approximately 1e-14), the declared positional seams remain closed,
and the post-projection triangle detector reports zero intersections and zero
degenerate triangles.

The same projection is much more intrusive for the other cutoffs: maximum
interior-node corrections are 0.3232 m for Cabin_Wall and 0.2113 m for
Fuel_Wall. This is a second reason not to use those cuts as the default
C1-constrained morph path.

A separate pinned native RCAIDE VLM run was executed on the unprojected and
C1-projected fuselage_section_3 morphs. Both runs produced finite solutions at
all five morph fractions with 912 panels. Across the sampled fractions, the
projection changed CLift by at most 0.0011%, induced drag by at most 0.0174%,
and pitching-moment coefficient by at most 0.0006%. These small differences
are consistent with the sub-centimeter local corrections at the current
mesh resolution.

This is encouraging evidence that the discrete C1 projection can be applied
without materially changing the current wing-only VLM result for this
candidate. It is not yet proof of physical aerodynamic equivalence: the
reference area and lifting-surface topology vary along the morph, and the
analysis still excludes the fuselage body-lift plane, tails, trim, viscous
drag, structural effects and full-thickness OML.


## Native VLM gradient verification (including C1 projection)

The pinned RCAIDE subsonic VLM is differentiable with respect to the sectioned
morph geometry through its JAX array-namespace path. The dedicated integration
script verifies gradients at alpha=0.5 against central finite differences
with an 80-panel lattice and C0 seam closure.

With C0 projection only, relative gradient errors were:

| Coefficient | Relative JAX/finite-difference error |
|---|---:|
| CLift | 1.213e-6 |
| CDrag_induced | 1.544e-6 |
| CM | 2.590e-7 |

The same test was repeated with the minimum-displacement C1 projection active
and the transverse derivative scales evaluated dynamically as a function of
the morph fraction. The relative errors remained:

| Coefficient | Relative JAX/finite-difference error |
|---|---:|
| CLift | 1.214e-6 |
| CDrag_induced | 1.542e-6 |
| CM | 2.601e-7 |

The scalar objective path through MorphOptimizationProblem and the reusable
NativeRCAIDEVLMObjective adapter also matched central finite differences
(1.214e-6 relative error for the CLift objective in the C1-projected case).
This validates the following chain for the tested subsonic, fixed-topology
wing/centerbody model:

morph fraction -> C0/C1 seam treatment -> sectioned VLM distribution ->
native RCAIDE VLM -> aerodynamic scalar -> JAX gradient.

The test does not cover supersonic flow, rotor-wake coupling, the 737 fuselage
body-lift plane, tails, trim, viscous/profile drag, or Mission integration.
The native VLM's supersonic induced-velocity path remains NumPy-only.
