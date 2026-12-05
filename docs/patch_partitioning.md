# Spanwise surface partitioning

## Purpose

Cross-layout aircraft often use different component organizations. A BWB may be represented as one blended-wing-body lifting surface, while a conventional aircraft may have a separate fuselage and wing. Before defining common patch correspondence, a source surface may need to be divided into named spanwise regions such as centerbody and outer wing.

The geometry module provides:

- slice_sectioned_surface(surface, start, end): extract one normalized spanwise interval and reparameterize it locally onto [0, 1].
- partition_sectioned_surface(surface, partitions): divide a surface into named contiguous intervals that exactly cover [0, 1].

Both operations are host-side NumPy preprocessing steps. They are not intended to run inside a JAX trace.

## Example

    from cross_layout_morphing.geometry import partition_sectioned_surface

    regions = partition_sectioned_surface(
        bwb_main_wing,
        {
            "centerbody": (0.0, 0.22),
            "outer_wing": (0.22, 1.0),
        },
        n_span={
            "centerbody": 12,
            "outer_wing": 24,
        },
    )

The cutoff 0.22 above is only an example. The appropriate split must be selected from the actual vehicle's geometry and design intent; it is not inferred automatically.

Each resulting patch has its own local span_eta in [0, 1], while retaining the original section-curve parameterization. Adjacent regions share the same interpolated boundary section.

## Validation and limitations

- Partition intervals must be contiguous, non-overlapping, and cover the full source interval [0, 1].
- Boundary stations are interpolated linearly when they do not coincide with source stations.
- Each region can be assigned a fixed number of stations for downstream compiled analysis.
- The operation does not create patch IDs, assign physical roles, or infer which 737 component corresponds to which BWB region.
- The operation does not guarantee smooth patch seams or physical geometric validity.

The next step is to define explicit source-patch selections and a canonical patch map for the 737-to-BWB pair.
