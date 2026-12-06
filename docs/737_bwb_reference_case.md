# Provisional RCAIDE 737-to-BWB reference pair

## Source-derived partition values

The pinned RCAIDE example files provide two useful geometric cut references:

- 737 fuselage width = 3.76 m.
- 737 main-wing projected span = 35.8 m, with xz-plane symmetry.
- BWB main-wing projected span = 48.37 m.
- BWB Cabin_Wall segment percent_span_location = 0.17 / 48.37 * 64, approximately 0.224933.

The provisional 737 wing cut is calculated as fuselage half-width divided by 737 wing semi-span:

    eta_737 = (0.5 * fuselage.width) / (0.5 * wing.spans.projected)

The BWB cut is read directly from the selected BWB wing segment's percent_span_location. The default segment is Cabin_Wall; Fuel_Wall can be selected instead. The vehicle importer now splits each BWB half-wing VLM surface at this exact segment before building the canonical correspondence, so the centerbody and outer-wing source patches are explicit.

These values are derived from the pinned VnV reference setup. They are not proof that the corresponding patches form a smooth or physically exact interface.

## Provisional mapping

The reference-case builder proposes:

- 737 fuselage VLM lifting-plane side -> BWB main-wing inboard region from root to Cabin_Wall.
- 737 main-wing region outboard of the fuselage half-width -> BWB main-wing region outboard of Cabin_Wall.

It constructs separate positive- and negative-side centerbody and outer-wing patches. Horizontal and vertical tails are excluded from this first canonical pair.

## Run on a machine with RCAIDE installed

    git submodule update --init --recursive
    python -m pip install -e upstream/RCAIDE_LEADS
    python -m pip install -e ".[test,jax]"
    python scripts/prepare_737_bwb_morph_pair.py
    python scripts/prepare_737_bwb_morph_pair.py --body-cutoff-tag Fuel_Wall

The script prints derived cutoffs, patch IDs, point-array shapes and coordinate bounds, plus per-patch quality and seam-gap metrics at alpha = 0, 0.25, 0.5, 0.75 and 1.0. It does not run the aerodynamic solver or write an optimized geometry.

## Important limitations

This mapping is deliberately provisional. RCAIDE's 737 fuselage VLM representation is a simplified horizontal lifting plane, whereas its wing is a separate camber-line surface. The BWB centerbody and outer wing are regions of one Blended_Wing_Body VLM surface. The selected intervals therefore create compatible array topology, but they do not automatically create matching patch edges.

In particular, the 737 fuselage-side edge and the 737 wing-root edge are not guaranteed to coincide as curves. The aligned pair must not be treated as a validated aircraft until seam residuals, overlap, local orientation, self-intersection and endpoint aerodynamic coefficients have been checked.

The seam report now quantifies those interface mismatches at the endpoints and intermediate morph states. The next step is to decide whether to trim/partition the source surfaces further or introduce explicit seam constraints; the current linear morph does not close a nonzero endpoint seam automatically.
