# RCAIDE baseline inspection: geometry and VLM integration

This note records source-level findings from the pinned upstream commit:

- Repository: leadsgroup/RCAIDE_LEADS
- Branch at selection: develop-compute_acceleration
- Commit: 32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469

## 1. RCAIDE already has a BWB component

Relevant source:

- RCAIDE/Library/Components/Wings/Blended_Wing_Body.py
- RCAIDE/Library/Components/Wings/Main_Wing.py
- RCAIDE/Library/Components/Wings/Segments/Blended_Wing_Body_Fuselage_Segment.py
- VnV/Vehicles/BWB.py

Blended_Wing_Body subclasses Main_Wing. Its planform is therefore represented through the existing wing/segment hierarchy, with additional center-body and cabin-related attributes. The BWB vehicle setup creates a Blended_Wing_Body component and appends multiple spanwise segments, including specialized blended-wing-body fuselage segments.

This is important: we should not invent a second, unrelated BWB component model. The first RCAIDE adapter should reuse the existing Wing/Main_Wing/Blended_Wing_Body hierarchy where it is physically appropriate.

## 2. The existing VLM wing path is section-based

Relevant source:

- RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/generate_wing_vortex_distribution.py
  - generate_wing_vortex_distribution: lines 23 onward
  - wing_lattice_inputs / write_wing_lattice_inputs: lines 341-368
  - wing_lattice_layout: lines 390-491
- RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/generate_vortex_distribution.py
  - wing and fuselage dispatch: lines 196-201

The wing lattice generator samples spanwise stations. At each station it obtains a segment index and a normalized airfoil camber-line coordinate array (airfoil_x, airfoil_z) from a precomputed layout. It then applies local chord, leading-edge sweep, dihedral, twist, control-surface deflection, and wing origin to generate panel corners, bound-vortex locations, and control points.

The layout is deliberately separated from traced numerical values: wing_lattice_layout is built on NumPy to fix the lattice structure, while generate_wing_vortex_distribution accepts that layout during JAX evaluation.

## 3. Important JAX integration constraint

The current wing_lattice_inputs function includes scalar wing values and per-segment values, but it does not include the per-station airfoil_x / airfoil_z arrays stored in the layout.

Therefore, a morphing method that changes only span, chord, sweep, twist, dihedral, and segment origins may fit the current scalar-input path relatively naturally.

A method that morphs the actual section/camber-line coordinates needs an explicit path for those changing arrays. The likely options are:

1. Extend the compiled lattice inputs so the fixed-size station airfoil coordinates are dynamic JAX inputs; or
2. Add a project-owned sectioned-surface lattice builder that produces the same VLM distribution data structure while keeping station and panel counts fixed.

The implementation must not assume that passing a JAX array in a layout automatically makes it part of the traced input set. The array namespace detection and compiled function signatures must be inspected and tested explicitly.

## 4. Conventional 737 and BWB have different component representations

Relevant source:

- VnV/Vehicles/Boeing_737.py
- VnV/Vehicles/BWB.py

The Boeing 737 reference vehicle uses a Main_Wing plus a separate fuselage component. The BWB reference vehicle uses a Blended_Wing_Body component as its main lifting surface, with a series of BWB fuselage/centerbody and outer-wing segments.

Consequently, a complete 737-to-BWB morph is not merely a change to one wing's planform numbers. It must account for how the conventional fuselage's aerodynamic representation transitions into the BWB centerbody lifting surface.

For the first implementation, keep the geometry representation patch-based and make the correspondence explicit. Do not silently drop the 737 fuselage or double-count the BWB centerbody.

## 5. Existing fuselage VLM path is not a generic section-surface importer

Relevant source:

- RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/generate_fuseform_vortex_distribution.py

The current fuseform generator derives its lattice from fuselage-level quantities such as width, length, nose/tail fineness, and origin. It does not consume the new SectionedSurface data structure.

This path may remain suitable for the conventional 737 endpoint, but it should not be treated as a general BWB or arbitrary outer-mold-line surface adapter.

## 6. Recommended integration sequence

1. Keep SectionedSurface as the project-owned common geometry representation.
2. Add a multi-patch aircraft container with stable patch IDs and explicit patch roles.
3. Build reference importers for the RCAIDE 737 Main_Wing/fuselage and BWB segment model.
4. Establish common section and curve correspondence before optimization.
5. Prototype a fixed-size VLM station layout from the morphed sections.
6. Verify VLM coefficients at both endpoints against the native RCAIDE reference models before attempting intermediate-layout optimization.
7. Add JAX derivatives only after endpoint and intermediate geometry/lattice agreement is established.

## 7. Current evidence boundary

The source inspection confirms the component hierarchy and VLM data flow described above. It does not yet establish that the present SectionedSurface arrays can be passed directly into RCAIDE VLM. That adapter and its numerical validation remain future work.
