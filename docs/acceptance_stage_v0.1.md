# LEADS Acceptance Stage v0.1

## 1. Purpose and freeze boundary

This document defines a repeatable workstation acceptance run for the current
LEADS cross-layout research stage. The purpose is to demonstrate what LEADS
adds around the pinned RCAIDE baseline, with numerical evidence and
visualizations that can be shown to a supervisor.

- Repository: `Luyi1235/LEADS`
- Acceptance branch: `feature/acceptance-v0.1-demo-ready`
- Pinned upstream RCAIDE commit:
  `32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469`
- Reference layouts: native 737, a 50% planform-transition screening hybrid,
  and native BWB.
- Recommended reproducibility environment: Python 3.11.

Do not update the RCAIDE submodule during acceptance. Do not merge this stage
into `main` as part of the acceptance run. Record the exact LEADS commit SHA,
RCAIDE submodule SHA, Python version and `pip freeze` output in the report.

## 1A. Six supervisor demonstration objectives

The workstation demonstration is limited to these six objectives:

1. Open native RCAIDE GUI cases for the 737, 50% transition and BWB (the
   exported 25% and 75% screening cases may also be shown).
2. Display the five-stage 737 → 25% → 50% → 75% → BWB geometry sequence.
3. Display patch topology activation curves and the corresponding JSON data.
4. Compare native RCAIDE and LEADS sectioned VLM coefficients for the 737 and
   BWB reference layouts.
5. Execute a native RCAIDE climb/cruise/descent Mission at the 50% transition
   with LEADS morphed aerodynamic and stability VLM callbacks installed.
6. Produce a comparable 737 / 50% transition / BWB report for mission range,
   fuel burn, force and pitch-moment trim residuals, static margin, OEW mass,
   CG and inertia validity.

The strict acceptance report blocks only on evidence required by these six
objectives. Additional JAX-gradient and control-allocation diagnostics remain
visible but are optional for this presentation stage.

## 2. What is being compared

RCAIDE remains the native aircraft, aerodynamic and mission framework. LEADS
adds a fixed-grid, section-based cross-layout representation and adapters that
connect it to selected native RCAIDE VLM and Mission paths.

| Capability | Pinned RCAIDE baseline | LEADS addition to accept |
|---|---|---|
| Aircraft definition | Separate native 737 and BWB Vehicle models | Canonical patch inventory and cross-layout correspondence |
| Geometry changes | Native component/planform editing | Fixed-grid section morphing with stable patch IDs |
| Topology changes | No shared 737-to-BWB topology morph in the baseline | Explicit patch birth/death weights and split/merge proxy correspondence |
| Geometry quality | Native component geometry routines | Seam, degeneracy and camber-sheet intersection diagnostics |
| Aerodynamics | Native VLM distributions and solver | Sectioned VLM lattice assembly and whole-vehicle morph injection into native VLM |
| Controls | Native per-layout control surfaces | 737 elevator-to-BWB elevator/elevon morph basis and control allocation |
| Trim and derivatives | Native mission/analysis solver | Cross-layout trim, nodewise diagnostics and JAX/finite-difference checks |
| Mission | Native sequential Mission | Morphed VLM geometry injection and standardized 737/transition/BWB mission cases |
| Mass properties | Native weight, CG and inertia recursions | Component inventory, explicit topology correspondence and layout-mass installation adapter |

All comparisons must use the same pinned RCAIDE source, flight condition,
panel discretization and solver settings within each comparison pair.

## 3. Acceptance cases and order

Run the gates in this order. A later gate must not be used to hide a failure in
an earlier one.

### A0 — Environment and baseline freeze

Record:

- `git rev-parse HEAD`
- `git -C upstream/RCAIDE_LEADS rev-parse HEAD`
- `python --version`
- `python -m pip freeze`

The upstream SHA must equal the pinned commit above. After checking out the
pinned RCAIDE_GUI revision in Section 4, record the complete environment:

```bash
python scripts/record_acceptance_environment.py --gui-root ../RCAIDE_GUI
```

This verifies all three repository revisions and writes
`validation-results/environment.json` plus
`validation-results/environment/pip-freeze.txt`.

### A1 — Lightweight unit and JAX tests

Install and run:

```bash
python -m pip install -e ".[test,jax,visualization]"
python -m pytest -q
```

Pass criteria: the complete test suite exits with code 0. Save the complete
test log; do not report a partial test selection as a full-suite pass.

### A2 — Native RCAIDE import and lattice-field parity

Run:

```bash
python scripts/validate_rcaide_vlm_adapter.py --vehicle 737
python scripts/validate_rcaide_vlm_adapter.py --vehicle bwb
python scripts/validate_rcaide_fuselage_adapter.py
python scripts/validate_sectioned_vlm_bridge.py --vehicle 737
python scripts/validate_sectioned_vlm_bridge.py --vehicle bwb
```

Pass criteria: imported native node arrays and the solver-input lattice fields
match the pinned RCAIDE generator at the documented tolerances. Save all JSON
reports.

### A3 — Full-aircraft native VLM parity

Run:

```bash
python scripts/validate_complete_vehicle_vlm.py --vehicle 737
python scripts/validate_complete_vehicle_vlm.py --vehicle bwb
```

Reference discretization: 24 spanwise by 8 chordwise panels, cosine spacing,
Mach 0.30, angle of attack 3 degrees, freestream speed 102 m/s and
horizontal-tail dynamic-pressure ratio 0.92. Propulsion wake coupling is
disabled in this comparison.

The documented reference coefficients are:

| Layout | Coefficient | Native RCAIDE | LEADS sectioned assembly |
|---|---|---:|---:|
| 737 | CLift | 0.5240664865 | 0.5240664865 |
| 737 | CDrag_induced | 0.00978457967 | 0.00978457967 |
| 737 | CM | 0.3086257852 | 0.3086257852 |
| BWB | CLift | 0.2887130241 | 0.2887130241 |
| BWB | CDrag_induced | 0.00443929001 | 0.00443929001 |
| BWB | CM | 0.5173405343 | 0.5173405343 |

Pass criteria: the current run reproduces native/sectioned coefficient parity
within the script's strict numerical tolerances and reports the known
fuselage-area metadata correction separately. These are inviscid VLM results
at one reference condition, not aircraft-level performance validation.

### A4 — Whole-vehicle topology morph

Run:

```bash
python scripts/validate_whole_vehicle_transition.py
python scripts/validate_morphed_737_bwb_vlm.py
python scripts/validate_morphed_737_bwb_vlm.py --body-cutoff-tag fuselage_section_3
python scripts/validate_morphed_737_bwb_vlm.py --body-cutoff-tag fuselage_section_3 --project-c1
```

Pass criteria:

- Native endpoint reconstruction matches the imported native patch inventory.
- The 737 endpoint contains 1,344 panels and the BWB endpoint 768 panels at
  the documented reference discretization.
- The 0, 0.25, 0.50, 0.75 and 1.0 geometry samples contain no degenerate
  panels in the tested VLM camber sheets.
- Every patch has an explicit activation weight. Inactive proxy geometry must
  not be sent to an unweighted VLM solve.

The topology morph is a VLM camber-sheet participation model. It is not a
full-thickness OML morph, a watertight solid, a structural load path or proof
of physical attachment.

### A5 — Seam, C1 and geometric-quality diagnostics

Run:

```bash
python scripts/prepare_737_bwb_morph_pair.py --scan-bwb-cutoffs
python scripts/prepare_737_bwb_morph_pair.py --body-cutoff-tag Fuel_Wall
python scripts/prepare_737_bwb_morph_pair.py --body-cutoff-tag fuselage_section_3
```

Pass criteria: retain the complete cutoff scan, seam-gap, tangent-mismatch,
projection-correction, degeneracy and intersection reports. Review the
projection corrections rather than treating a numerically closed seam as
proof that the reference OML is physically correct.

The current intersection checks operate on camber sheets. Full-thickness
upper/lower skins, leading/trailing-edge closures and complete fuselage OML
intersection checks remain outside this stage.

### A6 — Control-surface morph and native VLM gradients

Run:

```bash
python scripts/validate_activation_aware_vlm.py
python scripts/validate_737_bwb_control_surface_morph.py
python scripts/validate_737_bwb_stability_referenced_trim.py
python scripts/validate_complete_vehicle_vlm.py --vehicle 737 --deflection-wing horizontal_stabilizer --deflection-control-surface elevator --deflection-deg 5
python scripts/validate_complete_vehicle_vlm.py --vehicle bwb --deflection-wing main_wing --deflection-control-surface elevator --deflection-deg 5
python scripts/validate_complete_vehicle_vlm_jax_gradient.py --vehicle 737
python scripts/validate_complete_vehicle_vlm_jax_gradient.py --vehicle bwb
python scripts/validate_native_vlm_jax_gradient.py --body-cutoff-tag fuselage_section_3
python scripts/validate_native_vlm_jax_gradient.py --body-cutoff-tag fuselage_section_3 --project-c1
```

Pass criteria: retain control-basis mapping, native VLM coefficient/gradient
reports and central-finite-difference comparisons. Verify that the 737
horizontal-tail elevator mode maps to the intended BWB main-wing
elevator/elevon channels. Do not widen physical control bounds merely to force
a trim root.

### A7 — Morphed native Mission integration

Run the presentation-stage 50% transition case:

```bash
python scripts/validate_morphed_geometry_mission.py \
  --morph-fractions 0.5 \
  --output validation-results/morphed-geometry-native-mission.json
```

Pass criteria: the report must show that the native RCAIDE climb/cruise/descent
Mission at alpha=0.50 called both the morphed aerodynamic VLM and the matching
morphed neutral-point/stability calculation. Retain mission convergence,
normalized force and pitch-moment residuals, active patch weights, VLM call
counts and elevator commands.

The script now defaults to alpha=0.50 so the workstation does not spend most
of the demonstration run repeating the two endpoint missions. The extended
three-case run remains available with
`--morph-fractions 0.0 0.5 1.0`; it is not required for the six-goal demo.

This is a native Mission integration test using the current VLM camber-sheet
adapter. The carrier Vehicle still supplies mass, propulsion, reference
dimensions and other non-morphed properties; it is not a full OML/structural/
propulsion morph.

### A8 — 737 / transition / BWB Mission and trim

Run the baseline and moment-closed cases separately:

```bash
python scripts/validate_layout_mission_cases.py --mass-inventory-only \
  --report-output validation-results/layout-mission-cases.json
python scripts/validate_layout_mission_cases.py \
  --pitch-moment-trim --export-mass-inventories --mass-inventory-only \
  --report-output validation-results/layout-mission-pitch-trim.json
```

Pass criteria:

- All three RCAIDE Mission cases converge through climb, cruise and descent.
- Nodewise diagnostics are retained for every control point.
- In the moment-closed run, the force and pitching-moment residuals satisfy
  the script's tolerances in each segment.
- Report nonzero baseline pitching moment as a baseline condition, not as
  successful pitch trim.

Common screening conditions in the current case runner are 16,000 kg payload,
10,668 m cruise altitude, 230.412 m/s true airspeed, 1,852 km cruise leg,
6 m/s climb rate, 5 m/s descent rate and Mach reference 0.78.

The 50% transition case is a screening hybrid retaining the 737 fuselage,
engines, landing gear, vertical tail, fuel tanks and control topology while
interpolating selected planform/reference properties. It is not a structurally
validated BWB or a physically validated full-layout transition.

### A9 — Native mass inventory and OEW parity

Run:

```bash
python scripts/validate_layout_mass_properties.py
python scripts/validate_layout_mission_cases.py --export-mass-inventories --mass-inventory-only \
  --report-output validation-results/layout-mission-mass-inventory.json
```

The pitch-trim command above also exports the 737, 50%-transition and BWB
component inventories. The separate mass-inventory-only command below remains
available as an independent audit, but the six-goal report consumes the
inventories embedded in `layout-mission-pitch-trim.json`. The inventory-only
command must export all three component inventories and fail if any of the
following native parity checks fail:

- inventory OEW mass differs from RCAIDE native OEW beyond
  `max(1e-6 kg, 1e-9 × native OEW)`;
- inventory OEW CG differs from RCAIDE native OEW CG by more than 1e-6 m;
- inventory OEW inertia is finite and symmetric, positive semidefinite,
  and satisfies the principal-moment triangle inequality. This is a physical
  validity check, not a native RCAIDE inertia-parity check.

Check that native payload and propellant subclasses are preserved and excluded
from OEW. Retain per-component path, category, mass, CG and inertia data.

The inventory inertia tensor is an OEW-only aggregation. Do not compare it
directly with `vehicle.mass_properties.moments_of_inertia.tensor`: the pinned
RCAIDE vehicle MOI recursion includes dynamic Cabin/Propellant descendants
that the OEW inventory deliberately excludes. The report records the native
full-vehicle tensor for context and marks it explicitly non-comparable. A
separate native OEW-only inertia recursion is a follow-on closure item; no
native inertia-parity claim is made in this stage.

Important limitation: this stage provides a native mass-inventory and
installation framework. It does not yet provide an engineering-approved
737/50%-transition/BWB structural component correspondence table or a
validated structural mass model. Do not present interpolated mass as a
certified structural estimate.

### A10 — Joint mission design smoke test

Run:

```bash
python scripts/optimize_joint_mission_case.py --layout all --evaluate-only --pitch-moment-trim
```

Pass criteria: one fresh native RCAIDE Mission evaluation per layout,
convergence, and a complete report of design variables, outputs and
constraint residuals.

The repository's `.github/workflows/joint-mission-optimization.yml` is now
manual-only so pushes to feature branches do not accidentally start three
long Mission jobs. Use its `smoke` mode for one initial-design evaluation or
its `optimize` mode for the extended SLSQP run. This is an optional research
diagnostic, not a blocker for the six-goal workstation demonstration.

The full finite-difference SLSQP search is an optional extended test, not a
substitute for the smoke test:

```bash
python scripts/optimize_joint_mission_case.py --layout all --max-iterations 12 --tolerance 1.0e-4 --pitch-moment-trim
```

Report optimizer success, feasibility and constraint residuals separately.
Do not call an optimizer run successful merely because an objective value was
returned.

## 4. Visual demonstration

### LEADS topology morph visualization

Install the optional visualization dependency and run:

```bash
python scripts/export_acceptance_morph_visuals.py
```

Expected files under `validation-results/acceptance-visuals/`:

- `whole_vehicle_morph_sequence.png`: 737 → 25% → 50% → 75% → BWB VLM
  camber-sheet geometry sequence.
- `topology_activation.png`: patch activation-weight curves.
- `topology_activation.json`: machine-readable activation data.
- `visual_manifest.json`: discretization and scope metadata.

### RCAIDE native GUI

The GUI can display native RCAIDE Vehicle models. It does not directly display
LEADS' activation-weighted VLM morph as a full-thickness OML.

1. Clone `https://github.com/leadsgroup/RCAIDE_GUI.git` next to this
   repository as `../RCAIDE_GUI`, then check out the serializer revision
   validated by this stage:

   ```bash
   git clone https://github.com/leadsgroup/RCAIDE_GUI.git ../RCAIDE_GUI
   git -C ../RCAIDE_GUI checkout 56429200e1e1a2ab0456521405e744c9e8058007
   ```

2. Install the GUI runtime dependencies into the same environment, but
   deliberately omit `RCAIDE-LEADS` from the GUI dependency install so pip
   cannot replace the pinned `upstream/RCAIDE_LEADS` package:

   ```bash
   python -m pip install "PyQt6>=6.9.0" "pyqtgraph>=0.14.0" "pyvista>=0.46.0" "pyvistaqt>=0.11.0" "qt-material>=2.17" matplotlib plotly pandas pillow trimesh vtk contourpy cycler fonttools geographiclib geopy joblib kaleido python-dateutil pytz scikit-learn six tenacity threadpoolctl
   ```

3. Export the native GUI cases:

   ```bash
   python scripts/export_acceptance_gui_cases.py --gui-root ../RCAIDE_GUI
   ```

4. The exporter round-trips each JSON file through the GUI's
   `read_from_json` loader and checks the vehicle tag plus the wing, fuselage,
   nacelle, network and landing-gear component tags. A passing export therefore
   proves more than JSON syntax; it verifies the pinned GUI deserializer can
   reconstruct the native vehicle containers.

   The exporter applies two narrow compatibility edits to the local GUI
   checkout: it omits the GUI's unsupported `Hybrid` weights-analysis menu
   entry because the pinned RCAIDE revision does not provide that class, and
   updates the GUI's legacy battery-module import path to the pinned RCAIDE
   `Sources.Batteries.Modules` namespace. It does not alias Hybrid to another
   weight method or change RCAIDE source.

5. Launch the GUI from its source checkout:

   ```bash
   cd ../RCAIDE_GUI
   python main.py
   ```

6. Use `File → Open RCAIDE JSON...` to open the JSON files in
   `LEADS/validation-results/rcaide-gui-cases/`. The GUI opens its 3D
   geometry view after loading.

The GUI package exports 737, 25%, 50%, 75% and BWB cases. The intermediate
vehicles are explicitly labelled planform-transition screening hybrids.
Use the LEADS morph sequence PNG for the actual topology-aware VLM morph
demonstration; do not describe the GUI hybrid as the same geometry.

### Six-goal workstation run order

After installing the project and pinned RCAIDE dependencies and completing
the GUI setup above, run these commands from the LEADS repository root.
Mission evaluations are intentionally left to the workstation rather than
being started automatically by GitHub Actions:

```bash
mkdir -p validation-results

# Record the pinned environment.
python scripts/record_acceptance_environment.py --gui-root ../RCAIDE_GUI

# Goals 1–3: native GUI cases, five-stage geometry and patch activation.
python scripts/export_acceptance_gui_cases.py --gui-root ../RCAIDE_GUI
python scripts/export_acceptance_morph_visuals.py

# Goal 2: topology endpoint and intermediate geometry validity.
python scripts/validate_whole_vehicle_transition.py \
  > validation-results/whole-vehicle-transition.json

# Goal 4: native RCAIDE vs LEADS VLM parity.
python scripts/validate_complete_vehicle_vlm.py --vehicle 737 \
  > validation-results/complete-vehicle-vlm-737.json
python scripts/validate_complete_vehicle_vlm.py --vehicle bwb \
  > validation-results/complete-vehicle-vlm-bwb.json

# Goal 5: 50% transition connected to the native RCAIDE Mission.
python scripts/validate_morphed_geometry_mission.py \
  --morph-fractions 0.5 \
  --output validation-results/morphed-geometry-native-mission.json

# Goal 6: baseline, pitch trim, stability and OEW inventory comparisons.
python scripts/validate_layout_mission_cases.py --mass-inventory-only \
  --report-output validation-results/layout-mission-cases.json
python scripts/validate_layout_mission_cases.py \
  --pitch-moment-trim --export-mass-inventories --mass-inventory-only \
  --report-output validation-results/layout-mission-pitch-trim.json

# Assemble the supervisor-facing report and figures.
python scripts/build_acceptance_report.py --strict
```

The VLM and topology validation scripts emit JSON to standard output, so the
commands above capture their reports directly. Mission-case reports are also
written explicitly by `--report-output`. Preserve the terminal logs alongside
the JSON evidence if a command fails.

### Supervisor-ready metric plots

Using the JSON reports from A2–A10, prepare plots for:

1. Native RCAIDE vs LEADS CLift, CDrag_induced and CM parity.
2. Patch activation weight vs layout fraction.
3. OEW mass and OEW CG by layout, with native parity deltas shown.
4. Mission fuel burn, range, minimum static margin and force/moment residuals.
5. Control-surface commands/limits and trim residuals.

Every plot must state its model scope, units, flight condition and whether it
is a native endpoint, screening hybrid or intermediate VLM morph. Do not put
untrimmed baseline CM beside trimmed CM without labelling the distinction.

Build the machine-generated summary and metric-comparison figure after the
native validation commands complete:

```bash
python scripts/build_acceptance_report.py --strict
```

This writes `validation-results/acceptance-report.md` and
`validation-results/metric_comparisons.png`, including mission/trim/stability,
OEW mass-property and VLM coefficient comparison tables. Missing evidence is
reported as NOT RUN. Strict mode blocks only when one of the six-goal required
evidence gates is not PASS; optional JAX-gradient and control-allocation
diagnostics remain visible without blocking the presentation.

## 5. Required evidence package

Create the following directory without changing source files during the
acceptance run:

```text
validation-results/
  environment.json
  environment/
    pip-freeze.txt
  logs/
    unit-tests.log
    native-integration.log
    mission-baseline.log
    mission-pitch-trim.log
    mass-inventory.log
    joint-smoke.log
  whole-vehicle-transition.json
  complete-vehicle-vlm-737.json
  complete-vehicle-vlm-bwb.json
  morphed-geometry-native-mission.json
  layout-mission-cases.json
  layout-mission-pitch-trim.json
  acceptance-visuals/
    whole_vehicle_morph_sequence.png
    topology_activation.png
    metric_comparisons.png
  rcaide-gui-cases/
    *.json
    manifest.json
  screenshots/
    gui-737.png
    gui-transition-50.png
    gui-bwb.png
  acceptance-report.md
```

Use one status per gate: PASS, FAIL, WARN or NOT RUN. A report is PASS only
when the command exits successfully and the numerical acceptance criteria are
satisfied. Preserve complete logs for failures. Do not silently loosen
tolerances, change the pinned RCAIDE revision or edit core code during the
workstation run.

## 6. Known scope boundaries for the presentation

The following must be stated clearly to avoid overclaiming:

- Current cross-layout geometry is a fixed-grid VLM camber-sheet model, not a
  complete full-thickness OML morph.
- The whole-vehicle transition uses explicit continuation proxies and
  activation weights; it does not prove physical attachment or structural
  continuity.
- The 50% mission vehicle is a screening hybrid, not a validated BWB.
- The current Mission profile covers climb, cruise and descent; takeoff ground
  run, landing roll, approach, alternate and dispatch-reserve segments are not
  closed in this stage.
- Current mass-property work is an inventory/interpolation/installation
  framework, not a validated structural sizing model.
- Native VLM comparisons are inviscid and use the documented reference
  conditions; they do not validate viscous drag, propulsion wake coupling,
  aeroelasticity, loads, certification or dispatch performance.
