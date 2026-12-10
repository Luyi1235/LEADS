from types import SimpleNamespace

import numpy as np
import pytest

from cross_layout_morphing.mass_properties import (
    LayoutMassProperties,
    MassElement,
    MassElementCorrespondence,
    MassPropertiesInventory,
    extract_rcaide_mass_inventory,
    install_layout_mass_properties,
    interpolate_layout_mass_properties,
)


def tensor(ixx=1.0, iyy=2.0, izz=2.5):
    return np.diag([ixx, iyy, izz])


class FakeContainer(dict):
    def append(self, component):
        key = component.tag.lower()
        if key in self:
            raise ValueError(f"duplicate component key {key}")
        self[key] = component


class FakeComponent:
    def __init__(self, tag, mass, cg=(0.0, 0.0, 0.0), origin=(0.0, 0.0, 0.0), moi=None):
        self.tag = tag
        self.origin = np.asarray(origin, dtype=float).reshape(1, 3)
        self.mass_properties = SimpleNamespace(
            mass=float(mass),
            center_of_gravity=np.asarray(cg, dtype=float).reshape(1, 3),
            moments_of_inertia=SimpleNamespace(
                center=np.zeros(3),
                tensor=tensor() if moi is None else np.asarray(moi, dtype=float),
            ),
        )
        self.xz_plane_symmetric = False
        self.yz_plane_symmetric = False
        self.xy_plane_symmetric = False
        self.active = True
        self.power_draw = 0.0


class FakeVehicle:
    def __init__(self, wings, fuselages, *, max_takeoff=1000.0, payload=100.0, fuel=100.0):
        self.tag = "fake_vehicle"
        self.wings = wings
        self.fuselages = fuselages
        self.systems = FakeContainer()
        self.mass_properties = SimpleNamespace(
            operating_empty=None,
            max_takeoff=max_takeoff,
            max_payload=200.0,
            max_fuel=300.0,
            max_zero_fuel=None,
            payload=payload,
            fuel=fuel,
            takeoff=None,
            computed_takeoff=None,
            computed_fuel=None,
            center_of_gravity=[[0.0, 0.0, 0.0]],
            moments_of_inertia=SimpleNamespace(center=np.zeros(3), tensor=np.zeros((3, 3))),
        )


def make_element(tag, mass, cg, inertia=None, category="structure"):
    return MassElement(
        tag=tag,
        mass_kg=mass,
        center_of_gravity_m=cg,
        inertia_tensor_kg_m2=tensor() if inertia is None else inertia,
        category=category,
    )


def inventory(source_tag, elements, preserve=(), mtow=1000.0, payload=200.0, fuel=300.0):
    return MassPropertiesInventory(
        elements=tuple(elements),
        source_tag=source_tag,
        preserve_component_paths=tuple(preserve),
        max_takeoff_mass_kg=mtow,
        max_payload_mass_kg=payload,
        max_fuel_mass_kg=fuel,
    )


def _parallel_axis_for_test(mass, displacement):
    d = np.asarray(displacement, dtype=float)
    return mass * ((d @ d) * np.eye(3) - np.outer(d, d))


def test_extracts_native_component_inventory_and_global_cg():
    cabin = FakeComponent("cabin", 75.0, cg=(1.0, 0.0, 0.0))
    wing = FakeComponent("main_wing", 200.0, cg=(0.5, 0.0, 0.0), origin=(2.0, 0.0, 0.0))
    fuselage = FakeComponent("fuselage", 300.0, cg=(0.0, 0.0, 0.0), origin=(1.0, 0.0, 0.0))
    fuselage.cabins = {"cabin": cabin}
    vehicle = FakeVehicle({"main_wing": wing}, {"fuselage": fuselage})

    result = extract_rcaide_mass_inventory(
        vehicle,
        preserve_component_paths=("fuselages.fuselage.cabins.cabin",),
    )

    assert result.source_tag == "fake_vehicle"
    assert {item.tag for item in result.elements} == {"wings.main_wing", "fuselages.fuselage"}
    assert result.operating_empty_mass_kg == pytest.approx(500.0)
    wing_element = next(item for item in result.elements if item.tag == "wings.main_wing")
    np.testing.assert_allclose(wing_element.center_of_gravity_m, [2.5, 0.0, 0.0])
    assert result.preserve_component_paths == ("fuselages.fuselage.cabins.cabin",)


def test_extraction_applies_xz_symmetry_to_component_cg():
    wing = FakeComponent("main_wing", 10.0, cg=(1.0, 2.0, 3.0))
    wing.xz_plane_symmetric = True
    vehicle = FakeVehicle({"main_wing": wing}, {})
    result = extract_rcaide_mass_inventory(vehicle)
    np.testing.assert_allclose(result.elements[0].center_of_gravity_m, [1.0, 0.0, 3.0])


def test_interpolates_identical_component_paths_using_first_moment_and_inertia():
    source = inventory("a", [make_element("wings.main", 100.0, (0.0, 0.0, 0.0))])
    target = inventory("b", [make_element("wings.main", 200.0, (2.0, 0.0, 0.0))])
    model = interpolate_layout_mass_properties(source, target, 0.5)

    assert model.operating_empty_mass_kg == pytest.approx(150.0)
    np.testing.assert_allclose(model.center_of_gravity_m, [4.0 / 3.0, 0.0, 0.0])
    expected_i = 0.5 * (tensor() + _parallel_axis_for_test(100.0, [-4.0 / 3.0, 0.0, 0.0]))
    expected_i += 0.5 * (tensor() + _parallel_axis_for_test(200.0, [2.0 / 3.0, 0.0, 0.0]))
    np.testing.assert_allclose(model.inertia_tensor_kg_m2, expected_i)
    assert model.replace_component_paths == ("wings.main",)
    assert model.layout_fraction == pytest.approx(0.5)


def test_explicit_many_to_one_correspondence_aggregates_split_components():
    source = inventory("a", [make_element("tail.central", 20.0, (5.0, 0.0, 0.0))])
    target = inventory("b", [
        make_element("tail.left", 12.0, (6.0, -2.0, 0.0)),
        make_element("tail.right", 12.0, (6.0, 2.0, 0.0)),
    ])
    mapping = MassElementCorrespondence(
        "vertical_tail_system", ("tail.central",), ("tail.left", "tail.right")
    )
    model = interpolate_layout_mass_properties(source, target, 0.5, correspondences=(mapping,))
    assert model.operating_empty_mass_kg == pytest.approx(22.0)
    assert [element.tag for element in model.elements] == ["vertical_tail_system"]
    assert model.center_of_gravity_m == pytest.approx((5.545454545, 0.0, 0.0))


def test_unmapped_mass_components_are_rejected_by_default():
    source = inventory("a", [make_element("old_fuselage", 100.0, (0.0, 0.0, 0.0))])
    target = inventory("b", [make_element("new_centerbody", 120.0, (0.0, 0.0, 0.0))])
    with pytest.raises(ValueError, match="Unmapped mass-bearing components"):
        interpolate_layout_mass_properties(source, target, 0.5)


def test_lifecycle_fade_is_only_enabled_explicitly():
    source = inventory("a", [make_element("old_tail", 100.0, (0.0, 0.0, 0.0))])
    target = inventory("b", [make_element("new_twin_fins", 120.0, (0.0, 0.0, 0.0))])
    model = interpolate_layout_mass_properties(
        source, target, 0.25, allow_unmapped_lifecycle=True
    )
    by_tag = {element.tag: element.mass_kg for element in model.elements}
    assert by_tag["source_lifecycle:old_tail"] == pytest.approx(75.0)
    assert by_tag["target_lifecycle:new_twin_fins"] == pytest.approx(30.0)


def test_mass_element_rejects_nonphysical_inertia_tensor():
    with pytest.raises(ValueError, match="positive semidefinite"):
        make_element("bad", 1.0, (0.0, 0.0, 0.0), np.diag([-1.0, 1.0, 1.0]))


def test_mass_element_rejects_triangle_inequality_violation():
    with pytest.raises(ValueError, match="triangle inequality"):
        make_element("bad", 1.0, (0.0, 0.0, 0.0), np.diag([1.0, 1.0, 3.0]))


def test_install_replaces_native_masses_and_preserves_dynamic_components():
    cabin = FakeComponent("cabin", 75.0)
    wing = FakeComponent("main_wing", 200.0)
    fuselage = FakeComponent("fuselage", 300.0)
    fuselage.cabins = {"cabin": cabin}
    vehicle = FakeVehicle({"main_wing": wing}, {"fuselage": fuselage})
    target = inventory(
        "target",
        [
            make_element("wings.main_wing", 200.0, (2.0, 0.0, 0.0)),
            make_element("fuselages.fuselage", 300.0, (1.0, 0.0, 0.0)),
        ],
        preserve=("fuselages.fuselage.cabins.cabin",),
    )
    model = interpolate_layout_mass_properties(target, target, 0.5)
    report = install_layout_mass_properties(
        vehicle, model, component_factory=lambda: FakeComponent("placeholder", 0.0)
    )

    assert wing.mass_properties.mass == 0.0
    assert fuselage.mass_properties.mass == 0.0
    assert cabin.mass_properties.mass == pytest.approx(75.0)
    assert report.operating_empty_mass_kg == pytest.approx(500.0)
    assert report.takeoff_mass_kg == pytest.approx(700.0)
    assert len(vehicle.systems) == 2
    assert vehicle.mass_properties.operating_empty == pytest.approx(500.0)
    assert vehicle.mass_properties.takeoff == pytest.approx(700.0)
    assert vehicle.mass_properties.max_zero_fuel == pytest.approx(700.0)
    installed_origins = sorted(float(item.origin[0][0]) for item in vehicle.systems.values() if item.tag.startswith("layout_mass_element_"))
    assert installed_origins == pytest.approx([1.0, 2.0])


def test_install_is_idempotent_and_rejects_mtow_violation():
    wing = FakeComponent("main_wing", 200.0)
    vehicle = FakeVehicle({"main_wing": wing}, {}, payload=50.0, fuel=50.0)
    model = LayoutMassProperties(
        elements=(make_element("main", 900.0, (0.0, 0.0, 0.0)),),
        replace_component_paths=("wings.main_wing",),
        max_takeoff_mass_kg=1000.0,
        max_payload_mass_kg=200.0,
        max_fuel_mass_kg=300.0,
    )
    factory = lambda: FakeComponent("placeholder", 0.0)
    install_layout_mass_properties(vehicle, model, component_factory=factory)
    install_layout_mass_properties(vehicle, model, component_factory=factory)
    assert len(vehicle.systems) == 1
    vehicle.mass_properties.payload = 150.0
    with pytest.raises(ValueError, match="exceeds MTOW"):
        install_layout_mass_properties(vehicle, model, component_factory=factory)


def test_install_requires_explicit_replacement_paths():
    with pytest.raises(ValueError, match="replace_component_paths"):
        LayoutMassProperties(
            elements=(make_element("main", 10.0, (0.0, 0.0, 0.0)),),
            replace_component_paths=(),
        )


def test_extract_auto_preserves_native_cabin_payload_component():
    class Cabin(FakeComponent):
        pass

    cabin = Cabin("cabin", 90.0)
    fuselage = FakeComponent("fuselage", 250.0)
    fuselage.cabins = {"cabin": cabin}
    wing = FakeComponent("main_wing", 150.0)
    vehicle = FakeVehicle({"main_wing": wing}, {"fuselage": fuselage})

    result = extract_rcaide_mass_inventory(vehicle)

    assert result.preserve_component_paths == (
        "fuselages.fuselage.cabins.cabin",
    )
    assert {element.tag for element in result.elements} == {
        "wings.main_wing",
        "fuselages.fuselage",
    }
    assert result.operating_empty_mass_kg == pytest.approx(400.0)


def test_inventory_walker_handles_cycles_and_component_aliases():
    wing = FakeComponent("main_wing", 125.0)
    vehicle = FakeVehicle({"main_wing": wing}, {})
    vehicle.references = {"self": vehicle, "same_wing": wing}

    result = extract_rcaide_mass_inventory(vehicle)

    assert len(result.elements) == 1
    assert result.elements[0].tag == "wings.main_wing"
    assert result.operating_empty_mass_kg == pytest.approx(125.0)


def test_inventory_walker_skips_objects_with_unsafe_dynamic_attribute_lookup():
    class UnsafeForeignObject:
        def __getattr__(self, name):
            if name == "keys":
                raise OSError("keys: cannot open shared object file")
            raise AttributeError(name)

    wing = FakeComponent("main_wing", 75.0)
    vehicle = FakeVehicle({"main_wing": wing}, {})
    vehicle.foreign_handle = UnsafeForeignObject()

    result = extract_rcaide_mass_inventory(vehicle)

    assert len(result.elements) == 1
    assert result.operating_empty_mass_kg == pytest.approx(75.0)

def test_inventory_walker_skips_numba_compiler_ir_objects():
    class NumbaIRLike:
        __module__ = "numba.core.ir"

        def __init__(self, nested):
            self.nested = nested

        def __getattr__(self, name):
            if name == "mass_properties":
                raise KeyError(name)
            raise AttributeError(name)

    wing = FakeComponent("main_wing", 75.0)
    vehicle = FakeVehicle({"main_wing": wing}, {})
    vehicle.compiler_state = NumbaIRLike(FakeComponent("not_a_vehicle_component", 900.0))

    result = extract_rcaide_mass_inventory(vehicle)

    assert [element.tag for element in result.elements] == ["wings.main_wing"]
    assert result.operating_empty_mass_kg == pytest.approx(75.0)


def test_inventory_walker_tolerates_keyerror_from_dynamic_attribute_lookup():
    class KeyErrorData:
        def __init__(self, child):
            self.child = child

        def __getattr__(self, name):
            if name in {"mass_properties", "origin", "tag"}:
                raise KeyError(name)
            raise AttributeError(name)

    wing = FakeComponent("main_wing", 75.0)
    vehicle = FakeVehicle({"main_wing": wing}, {})
    vehicle.foreign_data = KeyErrorData(SimpleNamespace(marker="not a component"))

    result = extract_rcaide_mass_inventory(vehicle)

    assert [element.tag for element in result.elements] == ["wings.main_wing"]
    assert result.operating_empty_mass_kg == pytest.approx(75.0)

def test_inventory_walker_skips_class_objects_in_foreign_metadata():
    wing = FakeComponent("main_wing", 75.0)
    vehicle = FakeVehicle({"main_wing": wing}, {})
    vehicle.foreign_type_reference = FakeComponent

    result = extract_rcaide_mass_inventory(vehicle)

    assert [element.tag for element in result.elements] == ["wings.main_wing"]
    assert result.operating_empty_mass_kg == pytest.approx(75.0)

def test_inventory_discovery_preserves_concrete_propellant_subclasses():
    class Propellant(FakeComponent):
        pass

    class Jet_A(Propellant):
        pass

    wing = FakeComponent("main_wing", 75.0)
    fuel = Jet_A("Jet_A", 120.0)
    vehicle = FakeVehicle({"main_wing": wing}, {})
    vehicle.networks = {
        "fuel": {
            "sources": {
                "integral_tank": SimpleNamespace(fuel=fuel),
            },
        },
    }

    result = extract_rcaide_mass_inventory(vehicle)

    assert result.preserve_component_paths == (
        "networks.fuel.sources.integral_tank.fuel",
    )
    assert [element.tag for element in result.elements] == ["wings.main_wing"]
    assert result.operating_empty_mass_kg == pytest.approx(75.0)

