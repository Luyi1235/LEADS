# Initial geometry architecture

## Scope of this increment

This increment establishes a project-owned, fixed-grid section representation and a differentiable pointwise morphing kernel. It does not yet import arbitrary RCAIDE vehicle geometry, build a VLM lattice, or run a Mission.

## Data model

A SectionedSurface contains:

- span_eta: normalized spanwise section locations in [0, 1].
- curve_eta: normalized coordinate along each section curve in [0, 1].
- points: global coordinates with shape (n_span, n_curve, 3), where the final axis is (x, y, z).

The parameter grids must be strictly increasing and include both endpoints. All points on a given section must have consistent ordering and orientation between the two endpoint layouts.

The representation is intentionally generic: a section curve may represent an airfoil perimeter or another ordered constant-y cut. This class describes one surface patch; a complete aircraft will generally require multiple patches (e.g. left/right lifting surfaces, fuselage/body patches, and other lifting surfaces).

## Common-grid mapping

Two source layouts will generally have different station locations and point counts. Before morphing, each source surface is resampled onto the same caller-defined span_eta and curve_eta grids using piecewise-linear interpolation.

This resampling is currently a NumPy preprocessing operation. The differentiable kernel starts after the common-grid correspondence has been established. Therefore, this first increment provides derivatives with respect to the morph parameter and the aligned point arrays, but does not claim end-to-end differentiability through arbitrary CAD import or correspondence construction.

## Morphing kernel

For aligned point arrays P_A and P_B, the current kernel is

    P(alpha) = P_A + alpha * (P_B - P_A),  alpha in [0, 1].

The kernel is written using an injected array namespace. NumPy is the default; callers can pass jax.numpy to trace it with JAX. The scalar bounds are validated outside a JAX trace and should also be enforced by optimization variable bounds.

The linear interpolation is a baseline, not a guarantee of a physically valid intermediate aircraft. It can create self-intersections, local thickness collapse, or poor surface quality if endpoint point correspondence is unsuitable.

## Explicit limitations

- Point correspondence is assumed, not inferred.
- Only one surface patch is represented per SectionedSurface.
- The current interpolation is linear in Cartesian coordinates.
- No watertight solid reconstruction or collision detection is implemented.
- No RCAIDE Vehicle/Component adapter exists yet.
- No VLM mesh conversion or aerodynamic validation exists yet.
- No Mission or optimizer integration exists yet.

A BWB is not merely a conventional wing with a stretched root chord. Its central lifting-body region must be represented with suitable body/wing surface patches and validated as an aerodynamic lifting surface. This is a key requirement for the later multi-patch model.

## Planned next increments

1. Define a multi-patch aircraft geometry container and stable patch identifiers.
2. Implement import/export adapters for selected RCAIDE wing/fuselage representations.
3. Define geometry validity metrics (edge collapse, local orientation, self-intersection checks).
4. Map the fixed-grid surface patches to the RCAIDE VLM panel layout without changing array shapes during a traced evaluation.
5. Verify aerodynamic outputs and JAX derivatives against independent finite-difference runs.
