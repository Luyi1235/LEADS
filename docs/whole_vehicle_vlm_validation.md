# Whole-vehicle native RCAIDE VLM validation

## Pinned model and conditions

- RCAIDE upstream commit: `32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469`
- Native VLM, subsonic Mach 0.30
- Angle of attack: 3 degrees
- Freestream speed: 102 m/s
- Horizontal-tail dynamic-pressure ratio: 0.92
- Spanwise panels per surface: 24
- Chordwise panels per surface: 8
- Cosine spacing
- Propulsion wake coupling disabled

The validation compares the native generator with
`sectioned_aircraft_to_vlm_distribution` for the complete set of VLM surfaces
present in each pinned VnV reference vehicle. It compares common lattice
fields, static topology, component grouping, reference patch areas, and final
native VLM coefficients.

## 737

The 737 model contains seven VLM surfaces:

- Main wing: positive and negative sides
- Horizontal tail: positive and negative sides
- Vertical tail: one unsymmetric side
- Fuselage: positive and negative simplified lifting-plane sides

The resulting lattice contains 1,344 panels. Native and sectioned total
coefficients are identical to floating-point precision:

| Coefficient | Native RCAIDE | Sectioned multi-patch |
|---|---:|---:|
| CLift | 0.5240664864937868 | 0.5240664864937868 |
| CDrag_induced | 0.009784579667796426 | 0.009784579667796415 |
| CM | 0.30862578519047495 | 0.3086257851904744 |

The maximum relative patch-area difference after correcting the known
upstream fuselage-side accumulator defect is 0.1887%, within the 0.5%
validation tolerance.

## BWB

The BWB model contains four VLM surfaces:

- Blended wing: positive and negative sides
- Vertical tail: positive and negative sides

The resulting lattice contains 768 panels. Native and sectioned total
coefficients are identical to floating-point precision:

| Coefficient | Native RCAIDE | Sectioned multi-patch |
|---|---:|---:|
| CLift | 0.288713024097339 | 0.28871302409733884 |
| CDrag_induced | 0.004439290010227966 | 0.004439290010227962 |
| CM | 0.5173405343308614 | 0.517340534330861 |

The maximum relative patch-area difference is 0.2865%, within the 0.5%
validation tolerance. The BWB vertical-tail origin is mirrored with the
negative side, matching native RCAIDE coordinates.

## Upstream metadata issues retained as diagnostics

Two auxiliary metadata quirks are not copied into the project model:

1. The pinned fuseform generator does not reset its fuselage area accumulator
   between symmetry passes. The second side's `wing_areas` entry is doubled.
   The project adapter computes the correct per-side area; the validation
   corrects the native metadata for comparison and reports the raw value.
2. The native `symmetric_wings` array includes extra fuselage entries because
   the fuseform generator appends one flag per side plus a component flag.
   The project stores one symmetry flag per physical component. This array is
   not consumed by the pinned VLM solve and is reported separately.

## Scope

This establishes lattice and total coefficient parity for the complete
wing/tail/fuselage-lifting-plane VLM models at one subsonic condition. It does
not establish trim, control-surface authority, propulsion wake coupling,
viscous/profile drag, structural loads, mission performance, or full-thickness
outer-mold-line continuity. The 737 fuselage is RCAIDE's simplified lifting
plane; the BWB centerbody is part of its blended-wing component.

The next gate is finite-difference validation of JAX gradients through the
whole-vehicle native VLM objective, followed by aircraft trim and mission
integration.


## Full-vehicle JAX gradient validation

The native VLM objective was also differentiated through a topology-preserving
within-layout shape morph for each complete vehicle. This test uses the
sectioned geometry importer, explicit native component order, physical wing
grouping, the full native subsonic RCAIDE VLM, and the same scalar objective
path used by MorphOptimizationProblem. The finite-difference step is 0.001
at morph fraction 0.43.

The 737 gradient test contains 560 panels (seven surfaces at 16 by 5 panels).
The relative JAX/central-difference errors are:

| Coefficient | Relative gradient error |
|---|---:|
| CLift | 1.0804e-9 |
| CDrag_induced | 6.7810e-9 |
| CM | 5.8235e-10 |
| Combined native objective | 3.3367e-8 |

The BWB gradient test contains 320 panels (four surfaces at 16 by 5 panels).
The relative errors are:

| Coefficient | Relative gradient error |
|---|---:|
| CLift | 9.0420e-11 |
| CDrag_induced | 6.5766e-10 |
| CM | 1.7169e-11 |
| Combined native objective | 2.7831e-9 |

Thus the native VLM geometry-gradient path has now been finite-difference
validated for the complete fixed-layout 737 and BWB VLM surface inventories,
including tails and the 737 simplified fuselage lifting plane. The full
vehicle checks are within-layout shape perturbations; they do not turn the
737 and BWB appendage inventories into a single common topology.
