# Interactive 737-to-BWB geometry viewer

This utility exports an offline browser viewer with a draggable continuous layout slider and a companion uniform geometry scan.

## Run

From the LEADS repository root:

\`\`\`bash
python -m pip install -e ".[visualization]"
python scripts/export_interactive_morph_viewer.py
\`\`\`

Default outputs:

- \`validation-results/interactive-morph/interactive_morph_viewer.html\`
- \`validation-results/interactive-morph/morph_geometry_continuity_scan.json\`

Open the HTML file in a modern browser. Dragging the slider from 0% to 100% evaluates the LEADS fixed-grid endpoint interpolation at the selected alpha and updates the VLM camber-sheet patches and their lifecycle opacity. The slider is not limited to the 0/25/50/75/100% demonstration samples.

The companion scan defaults to 101 uniformly spaced states (0% through 100% at 1% increments). It checks finite coordinates, collapsed edges and degenerate panels on active patches, and records adjacent-normal diagnostics and per-step node displacement.

## Important scope

This is a geometry-only interactive viewer for LEADS' VLM camber-sheet representation. It does not create a full-thickness outer-mold-line model, structural geometry, a new RCAIDE Vehicle, or a Mission result. The scan does not certify watertightness or self-intersection freedom. The 737 and BWB endpoints are reconstructed from the pinned RCAIDE reference models.
