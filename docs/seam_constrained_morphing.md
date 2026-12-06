# Seam-constrained morphing

## Purpose

A seam metric diagnoses a gap but does not change the geometry. This module
adds an array-only projection that makes two explicitly declared patch edges
coincide during a morph.

## Usage

    from cross_layout_morphing.geometry.constraints import (
        seam_constrained_morph_points,
        seam_constraint_correction_metrics,
    )

    corrections_737 = seam_constraint_correction_metrics(aligned_737, seams)
    corrections_bwb = seam_constraint_correction_metrics(aligned_bwb, seams)

    points = seam_constrained_morph_points(
        aligned_737, aligned_bwb, seams, alpha=0.5
    )

For every corresponding node pair, the two edges are moved to their
arithmetic midpoint. The operation returns new patch point arrays and does
not mutate either endpoint AircraftGeometry.

## Parameter-grid contract

Unlike the diagnostic seam comparison, the projection requires identical
boundary parameter grids after applying the optional reverse_b orientation.
This ensures the stored edge polylines are node-for-node identical after
projection. Resample both adjacent patches to a shared edge grid before
calling the projection. If two constraints on the same patch touch the same
boundary node (including a shared corner), the call is rejected rather than
silently applying order-dependent updates.

## Endpoint correction

An open endpoint cannot remain geometrically unchanged while also becoming
seam-closed. If the original pointwise gap is d, the equal-weight midpoint
projection moves each side by d/2. Use
seam_constraint_correction_metrics to quantify maximum and RMS gaps and
point corrections on both endpoints.

If a reference endpoint must be preserved exactly, its seams must already be
closed before the morph. The projection preserves already-closed endpoints
to numerical precision; it changes open endpoint boundaries by design.

## JAX behavior

Pass xp=jax.numpy to seam_constrained_morph_points inside a differentiated
objective. Aircraft metadata, seam declarations, and parameter-grid checks
are static host-side inputs. The point projection uses array operations and
JAX indexed updates, so gradients can propagate through both the interpolation
and the midpoint projection.

## Scope

The projection guarantees coincidence only for the declared, node-matched
VLM patch boundary polylines. It does not impose tangent continuity, trim
source geometry, create a watertight full-thickness outer-mold-line surface,
prevent non-adjacent self-intersection, or establish aerodynamic equivalence.


## Differentiable soft penalty

The midpoint projection is useful when a closed seam is required at every
evaluation, but it modifies open endpoint geometries. For gradient-based
optimization, a soft penalty can instead be added to the aerodynamic objective:

    from cross_layout_morphing.geometry.constraints import (
        morphed_aircraft_seam_penalty,
    )

    seam_loss = morphed_aircraft_seam_penalty(
        aligned_737,
        aligned_bwb,
        seams,
        alpha,
        length_scale=characteristic_aircraft_length,
        xp=jnp,
    )
    total_loss = aerodynamic_loss + seam_weight * seam_loss

The penalty is the mean squared Euclidean gap per boundary node, divided by
the square of the supplied characteristic length. It is dimensionless when
length_scale uses the same units as the geometry. The seam_weight controls
the tradeoff against the aerodynamic objective and must be selected through
optimization studies; it is not inferred by the geometry package.

aircraft_seam_residuals returns the oriented raw gap vectors for custom
objectives. These residual and penalty functions are differentiable with JAX.
Unlike midpoint projection, residual evaluation permits multiple seams to
share patch corners because it does not modify any nodes.
