# Activation-aware native VLM circulation solve

## Discrete system

The sectioned VLM adapter creates a fixed panel inventory. Let A be the
native aerodynamic influence matrix, b the native normal-flow RHS, and a_i
the lifecycle weight for target panel i. Physical circulation is solved from

    [diag(a) A + diag((1-a) diag(A))] Gamma = diag(a) b.

For a_i=1, row i is the native no-penetration equation. For a_i=0, row i
reduces to A_ii Gamma_i=0, so circulation is exactly zero. Its column then
contributes no induced velocity to active target rows. At a partial weight,
the row blends tangency residual with a self-influence regularizer. The
equation is continuous in a and preserves the exact active subsystem at
either layout endpoint, assuming the native AIC diagonal is nonzero.

This is not equivalent to multiplying panel coordinates or areas by a.
Geometry, normals, control points and reference quantities remain independent
of activation.

## RCAIDE integration

The activation-aware solver creates a private function-global namespace around
the pinned RCAIDE VLM callable. It redirects the native AIC and RHS builders
only for that invocation; it does not edit or monkey-patch the installed
RCAIDE module. Native VLM postprocessing receives physical circulation values. The wrapper
also scales RCAIDE's strip-based exposed-leading-edge flag with the lifecycle
weight. This is necessary because the native leading-edge suction correction
contains a freestream-only term even when a panel's circulation is zero;
without the flag scaling, an inactive swept panel could retain spurious suction
loads. The native pressure, induced-drag and moment calculations remain in use.

The objective expands one lifecycle weight per patch into panel weights using
the distribution's static n_sw * n_cw counts. The distribution records its
patch_ids, and the objective checks exact patch-order equality before mapping
weights. Native vehicle wing components must precede fuselage lifting planes,
as expected by the existing RCAIDE postprocessor.

The validated path uses RCAIDE's default body-frame influence matrix
(use_VORLAX_matrix_calculation=False). The alternate VORLAX matrix branch is
explicitly rejected because its EW matrix is also reused for leading-edge
postprocessing and needs a separate, correctly weighted velocity field.

## Endpoint semantics and limitations

At either endpoint, inactive panels have exactly zero circulation and active
rows reduce to the original native VLM system restricted to active panels.
The native integration regression compares CLift, induced drag and CM against
the original 737 and BWB endpoint inventories. Intermediate states are
checked for finite coefficients and JAX/finite-difference gradient agreement.

This is a topology-relaxation model, not yet a validated physical model of
fin attachment, wake separation, aeroelasticity, viscous interference or
collision freedom of the fixed proxy surfaces.
