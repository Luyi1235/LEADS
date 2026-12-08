import numpy as np
import pytest

from cross_layout_morphing.reference_cases.control_surface_transition import (
    ControlSurfaceMorphBasis,
)


def test_control_surface_basis_interpolates_endpoint_modes_and_jax_gradient():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    source = np.zeros((1, 3, 4, 3))
    target = np.zeros_like(source)
    source[0, :, :, 2] = 0.1
    target[0, :, :, 2] = 0.3
    basis = ControlSurfaceMorphBasis(
        source_modes={"wing": source},
        target_modes={"wing": target},
    )
    def total(alpha):
        return jnp.sum(basis(alpha, jnp)["wing"])
    alpha = .35
    automatic = float(jax.grad(total)(alpha))
    finite = (float(total(alpha + 1.e-4)) - float(total(alpha - 1.e-4))) / 2.e-4
    np.testing.assert_allclose(automatic, finite, rtol=1.e-7, atol=1.e-7)
    np.testing.assert_allclose(
        np.asarray(basis(0.0, np)["wing"]), source, rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        np.asarray(basis(1.0, np)["wing"]), target, rtol=0.0, atol=0.0
    )


def test_control_surface_basis_requires_matching_endpoint_inventories():
    values = np.zeros((1, 3, 4, 3))
    with pytest.raises(ValueError, match="same non-empty patch IDs"):
        ControlSurfaceMorphBasis(
            source_modes={"wing": values},
            target_modes={"tail": values},
        )


def test_control_surface_basis_rejects_nonfinite_or_incompatible_modes():
    values = np.zeros((1, 3, 4, 3))
    bad = values.copy()
    bad[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        ControlSurfaceMorphBasis({"wing": values}, {"wing": bad})
    with pytest.raises(ValueError, match="share shape"):
        ControlSurfaceMorphBasis(
            {"wing": values}, {"wing": np.zeros((1, 4, 4, 3))}
        )


def test_control_basis_records_composite_bwb_elevon_surface_mapping():
    values = np.zeros((1, 3, 4, 3))
    basis = ControlSurfaceMorphBasis(
        source_modes={"wing": values},
        target_modes={"wing": values},
        target_control_surface_tags=("elevator", "flap", "aileron"),
        target_elevon_tags=("flap", "aileron"),
        target_control_sign=-1.0,
        control_surface_tag="elevator+aileron",
    )
    assert basis.target_control_surface_tags == ("elevator", "flap", "aileron")
    assert basis.target_elevon_tags == ("flap", "aileron")
    assert basis.target_control_sign == -1.0
    with pytest.raises(ValueError, match="unique non-empty"):
        ControlSurfaceMorphBasis(
            source_modes={"wing": values},
            target_modes={"wing": values},
            target_control_surface_tags=("elevator", "elevator"),
        )


def test_control_surface_basis_records_valid_target_allocation_weights():
    values = np.zeros((1, 3, 4, 3))
    basis = ControlSurfaceMorphBasis(
        source_modes={"wing": values},
        target_modes={"wing": values},
        target_control_surface_tags=("elevator", "flap", "aileron"),
        target_control_surface_weights=(0.2, -0.6, 0.7745966692),
    )
    np.testing.assert_allclose(
        basis.target_control_surface_weights,
        (0.2, -0.6, 0.7745966692),
    )


def test_control_surface_basis_rejects_invalid_target_allocation_weights():
    values = np.zeros((1, 3, 4, 3))
    with pytest.raises(ValueError, match="one finite value"):
        ControlSurfaceMorphBasis(
            source_modes={"wing": values},
            target_modes={"wing": values},
            target_control_surface_tags=("elevator", "aileron"),
            target_control_surface_weights=(1.0,),
        )
    with pytest.raises(ValueError, match="one finite value"):
        ControlSurfaceMorphBasis(
            source_modes={"wing": values},
            target_modes={"wing": values},
            target_control_surface_tags=("elevator",),
            target_control_surface_weights=(1.2,),
        )
