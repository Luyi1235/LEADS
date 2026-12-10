from types import SimpleNamespace

import numpy as np
import pytest

from cross_layout_morphing.mass_properties import (
    MassElement,
    aggregate_mass_properties,
    apply_mass_properties_to_vehicle,
    interpolate_mass_ledgers,
)


def element(tag, mass, cg, inertia=None):
    return MassElement(
        component_id=tag,
        mass=mass,
        center_of_gravity=cg,
        inertia_tensor=inertia if inertia is not None else np.zeros((3, 3)),
    )


def test_aggregate_mass_and_center_of_gravity():
    result = aggregate_mass_properties([
        element("wing", 10.0, (0.0, 0.0, 0.0)),
        element("fuselage", 30.0, (4.0, 0.0, 0.0)),
    ])
    assert result.mass == pytest.approx(40.0)
    assert result.center_of_gravity == pytest.approx((3.0, 0.0, 0.0))


def test_parallel_axis_tensor_includes_off_diagonal_terms():
    result = aggregate_mass_properties([
        element("left", 1.0, (0.0, 1.0, 0.0)),
        element("right", 1.0, (0.0, -1.0, 0.0)),
    ])
    tensor = np.asarray(result.inertia_tensor)
    assert tensor[0, 0] == pytest.approx(2.0)
    assert tensor[2, 2] == pytest.approx(2.0)
    assert tensor[1, 1] == pytest.approx(0.0)


def test_interpolation_supports_layout_topology_activation():
    left = [element("fuselage", 100.0, (0.0, 0.0, 0.0))]
    right = [
        element("centerbody", 60.0, (1.0, 0.0, 0.0)),
        element("fuselage", 80.0, (2.0, 0.0, 0.0)),
    ]
    middle = interpolate_mass_ledgers(left, right, 0.5)
    by_id = {item.component_id: item for item in middle}
    assert by_id["centerbody"].mass == pytest.approx(30.0)
    assert by_id["fuselage"].mass == pytest.approx(90.0)
    assert by_id["fuselage"].center_of_gravity == pytest.approx((1.0, 0.0, 0.0))


def test_endpoint_interpolation_reproduces_endpoint_mass():
    left = [element("wing", 10.0, (0.0, 0.0, 0.0))]
    right = [element("wing", 20.0, (2.0, 0.0, 0.0))]
    assert aggregate_mass_properties(interpolate_mass_ledgers(left, right, 0.0)).mass == pytest.approx(10.0)
    assert aggregate_mass_properties(interpolate_mass_ledgers(left, right, 1.0)).mass == pytest.approx(20.0)


def test_rejects_duplicate_ids_and_nonphysical_mass():
    with pytest.raises(ValueError, match="unique"):
        aggregate_mass_properties([element("wing", 1.0, (0, 0, 0)), element("wing", 1.0, (0, 0, 0))])
    with pytest.raises(ValueError, match="non-negative"):
        element("bad", -1.0, (0, 0, 0))


def test_rejects_non_symmetric_or_non_psd_inertia():
    with pytest.raises(ValueError, match="symmetric"):
        element("bad", 1.0, (0, 0, 0), [[1, 1, 0], [0, 1, 0], [0, 0, 1]])
    with pytest.raises(ValueError, match="positive semidefinite"):
        element("bad", 1.0, (0, 0, 0), [[-1, 0, 0], [0, 1, 0], [0, 0, 1]])


def test_apply_to_vehicle_preserves_explicit_mass_and_inertia():
    props = aggregate_mass_properties([element("airframe", 12.0, (1, 2, 3))])
    vehicle = SimpleNamespace(mass_properties=SimpleNamespace(
        center_of_gravity=None,
        moments_of_inertia=SimpleNamespace(tensor=np.zeros((3, 3))),
        takeoff=99.0,
    ))
    apply_mass_properties_to_vehicle(vehicle, props, set_takeoff_mass=False)
    assert np.asarray(vehicle.mass_properties.center_of_gravity).reshape(3) == pytest.approx((1, 2, 3))
    assert vehicle.mass_properties.takeoff == 99.0


def test_apply_to_vehicle_writes_takeoff_mass_when_requested():
    props = aggregate_mass_properties([element("airframe", 12.0, (0, 0, 0))])
    vehicle = SimpleNamespace(mass_properties=SimpleNamespace(
        center_of_gravity=None,
        moments_of_inertia=SimpleNamespace(tensor=np.zeros((3, 3))),
        takeoff=0.0,
    ))
    apply_mass_properties_to_vehicle(vehicle, props)
    assert vehicle.mass_properties.takeoff == pytest.approx(12.0)



def test_preserve_vehicle_mass_properties_disables_only_cg_and_moi_recalculation():
    from cross_layout_morphing.mass_properties import preserve_vehicle_mass_properties

    analysis = SimpleNamespace(settings=SimpleNamespace(
        run_center_of_gravity_analysis=True,
        run_moments_of_inertia_analysis=True,
        run_weights_analysis=True,
        update_fuel_mass=True,
    ))
    assert preserve_vehicle_mass_properties(analysis) is analysis
    assert analysis.settings.run_center_of_gravity_analysis is False
    assert analysis.settings.run_moments_of_inertia_analysis is False
    assert analysis.settings.run_weights_analysis is True
    assert analysis.settings.update_fuel_mass is True


def test_preserve_vehicle_mass_properties_rejects_incompatible_analysis():
    from cross_layout_morphing.mass_properties import preserve_vehicle_mass_properties

    with pytest.raises(TypeError, match="missing required fields"):
        preserve_vehicle_mass_properties(SimpleNamespace(settings=SimpleNamespace()))
