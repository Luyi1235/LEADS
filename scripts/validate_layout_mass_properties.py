"""Native RCAIDE smoke test for layout-dependent mass installation."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import RCAIDE

from cross_layout_morphing.mass_properties import (
    LayoutMassProperties,
    MassElement,
    extract_rcaide_mass_inventory,
    install_layout_mass_properties,
)
from RCAIDE.Library.Methods.Mass_Properties.Center_of_Gravity import (
    compute_vehicle_center_of_gravity,
)
from RCAIDE.Library.Methods.Mass_Properties.Moment_of_Inertia import (
    compute_vehicle_moment_of_inertia,
)


def main() -> None:
    data = RCAIDE.Framework.Core.Data()
    data.tag = "layout_mass_property_probe"
    data.mass_properties = RCAIDE.Framework.Core.Data()
    data.mass_properties.operating_empty = 400.0
    data.mass_properties.max_takeoff = 1000.0
    data.mass_properties.max_payload = 200.0
    data.mass_properties.max_fuel = 300.0
    data.mass_properties.max_zero_fuel = 600.0
    data.mass_properties.payload = 0.0
    data.mass_properties.fuel = 0.0
    data.mass_properties.takeoff = 400.0
    data.mass_properties.computed_takeoff = None
    data.mass_properties.computed_fuel = None
    data.mass_properties.center_of_gravity = [[0.0, 0.0, 0.0]]
    data.mass_properties.moments_of_inertia = RCAIDE.Framework.Core.Data()
    data.mass_properties.moments_of_inertia.tensor = np.zeros((3, 3))
    data.systems = RCAIDE.Library.Components.Component.Container()

    legacy = RCAIDE.Library.Components.Component()
    legacy.tag = "legacy_structure"
    legacy.origin = np.asarray([[0.5, 0.0, 0.0]])
    legacy.mass_properties.mass = 400.0
    legacy.mass_properties.center_of_gravity = [[0.0, 0.0, 0.0]]
    legacy.mass_properties.moments_of_inertia.tensor = np.diag([100.0, 200.0, 250.0])
    data.systems.append(legacy)

    endpoint_inventory = extract_rcaide_mass_inventory(data)
    assert endpoint_inventory.operating_empty_mass_kg == 400.0
    assert endpoint_inventory.elements[0].tag == "systems.legacy_structure"

    model = LayoutMassProperties(
        elements=(
            MassElement(
                tag="layout_structural_equivalent",
                mass_kg=400.0,
                center_of_gravity_m=(2.0, 0.0, 0.0),
                inertia_tensor_kg_m2=(
                    (10.0, 0.0, 0.0),
                    (0.0, 20.0, 0.0),
                    (0.0, 0.0, 25.0),
                ),
                category="structure",
            ),
        ),
        replace_component_paths=("systems.legacy_structure",),
        max_takeoff_mass_kg=1000.0,
        max_payload_mass_kg=200.0,
        max_fuel_mass_kg=300.0,
        layout_fraction=0.5,
    )
    install_layout_mass_properties(data, model)

    assert legacy.mass_properties.mass == 0.0
    assert data.mass_properties.operating_empty == 400.0
    assert data.mass_properties.takeoff == 400.0

    cg_columns = ["Component", "Mass (kg)", "CG x (m)", "CG y (m)", "CG z (m)"]
    cg_df = pd.DataFrame(columns=cg_columns)
    cg, mission_mass, _, _ = compute_vehicle_center_of_gravity(
        data, cg_df, overwrite_center_of_gravity=True, verbose=False
    )
    np.testing.assert_allclose(cg, [[2.0, 0.0, 0.0]], atol=1.0e-12)
    np.testing.assert_allclose(mission_mass, [400.0], atol=1.0e-12)

    moi_columns = [
        "Component", "Mass (kg)", "Ixx (kg·m²)", "Iyy (kg·m²)", "Izz (kg·m²)",
        "Ixy (kg·m²)", "Ixz (kg·m²)", "Iyz (kg·m²)",
    ]
    moi_df = pd.DataFrame(columns=moi_columns)
    moi, _ = compute_vehicle_moment_of_inertia(
        data, moi_df, overwrite_moment_of_intertia=True, verbose=False
    )
    expected = np.diag([10.0, 20.0, 25.0])
    np.testing.assert_allclose(moi, expected, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(data.mass_properties.moments_of_inertia.tensor, expected)

    print(json.dumps({
        "status": "passed",
        "inventory_component_count": len(endpoint_inventory.elements),
        "installed_system_component_count": sum(
            item.tag.startswith("layout_mass_element_")
            for item in data.systems.values()
        ),
        "operating_empty_mass_kg": float(data.mass_properties.operating_empty),
        "native_mission_cg_m": np.asarray(cg).tolist(),
        "native_inertia_tensor_kg_m2": np.asarray(moi).tolist(),
        "replaced_component_mass_kg": float(legacy.mass_properties.mass),
    }, indent=2))


if __name__ == "__main__":
    main()
