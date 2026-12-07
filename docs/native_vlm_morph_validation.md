# Native RCAIDE VLM validation across the 737-to-BWB morph

## Purpose

The script scripts/validate_morphed_737_bwb_vlm.py exercises the pinned RCAIDE VLM
solver on the project's four-patch, wing/centerbody camber-surface morph.
Unlike the lattice parity checks, this step actually calls RCAIDE's VLM
solver for every requested morph fraction and requires finite aerodynamic
coefficients.

The native integration workflow runs this script after the native wing-node,
fuselage-node, lattice-parity, and reference-pair checks. Its JSON output is
stored as validation-results/morphed-vlm-737-bwb.json in the
rcaide-native-validation workflow artifact.

## Default run

    python scripts/validate_morphed_737_bwb_vlm.py

Default conditions are alpha = 3 deg, Mach = 0.30, and velocity =
102 m/s (Mach times the configured 340 m/s speed of sound). The five default
morph fractions are 0, 0.25, 0.5, 0.75, and 1. The VLM lattice contains 912
panels over four explicitly represented positive/negative centerbody and
outer-wing patches.

The solver geometry reference area is calculated from the current morphed
patch areas, reference span from the full Y extent, and reference chord from
area/span. The moment reference point is linearly interpolated between the
two source vehicles' configured centers of gravity. This is a controlled
geometry-sensitivity calculation, not a trim analysis.

## Observed baseline run

The first native solver run on commit 70fc8b9 completed at all five morph
fractions. The following coefficients are from the pinned RCAIDE VLM solver:

| Morph fraction | Reference area (m2) | CLift | CDrag_induced | CM |
|---:|---:|---:|---:|---:|
| 0.00 | 124.325 | 0.502668 | 0.008814 | 0.287415 |
| 0.25 | 189.193 | 0.347149 | 0.005584 | 0.287257 |
| 0.50 | 273.169 | 0.256287 | 0.003944 | 0.247118 |
| 0.75 | 376.227 | 0.199969 | 0.003026 | 0.208834 |
| 1.00 | 498.360 | 0.162992 | 0.002470 | 0.178494 |

These values establish that the current four-patch morph can be assembled
into a VLM distribution and solved by the pinned native solver. They are
not evidence of improved aerodynamic efficiency: the reference area and
span change throughout the sequence, the CG reference also changes, and the
flight condition is not trimmed to equal lift or equal load factor.

## Scope and interpretation

Included:
- 737/BWB wing and centerbody VLM camber-surface patches
- Fixed panel topology across the morph
- Native RCAIDE horseshoe-vortex influence calculation and coefficient
  post-processing
- Five intermediate geometry samples
- Finite-value and non-negative induced-drag checks

Excluded:
- The 737 fuselage lifting-plane/body-lift contribution
- Horizontal and vertical tails
- Propulsor/rotor wake coupling
- Viscous/profile/wave drag and transition
- Aircraft trim, control deflections, stability derivatives
- Aeroelasticity, structural loads, mass/fuel/payload redistribution
- Full-thickness OML continuity, non-adjacent self-intersection, and
  manufacturing constraints

Consequently, the coefficients are for the isolated four-patch lifting
surface model, not whole-aircraft performance. In particular, they must not
be used as a 737-versus-BWB efficiency comparison.

## Next validation gates

1. Add tails and the required fuselage/body-lift model without double-counting
   the inboard wing/centerbody panels.
2. Establish a common reference-area, reference-span, and moment-reference
   convention for cross-layout coefficient comparisons.
3. Run matched-lift or trimmed cases across the morph sequence, then sweep
   alpha and Mach.
4. Compare the original 737 and BWB reference cases against their native
   RCAIDE vehicle analyses before interpreting intermediate configurations.
5. Add full-thickness OML and structural checks before treating the morph as
   a physical aircraft configuration.
