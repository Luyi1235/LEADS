"""Layout-dependent aircraft mass properties for native RCAIDE Mission use.

The module separates endpoint component inventories, explicit topology
correspondence, and installation on a fresh native RCAIDE Vehicle. It does
not infer structural mass from VLM camber surfaces.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


_ZERO_TENSOR = np.zeros((3, 3), dtype=float)
_IDENTITY = np.eye(3, dtype=float)
_LAYOUT_MASS_TAG_PREFIX = "layout_mass_element_"


def _vector3(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.size != 3 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain exactly three finite values.")
    return np.array(array.reshape(3), dtype=float, copy=True)


def _inertia_tensor(value: Any, name: str) -> np.ndarray:
    tensor = np.asarray(value, dtype=float)
    if tensor.shape != (3, 3) or not np.all(np.isfinite(tensor)):
        raise ValueError(f"{name} must be a finite 3-by-3 tensor.")
    scale = max(1.0, float(np.max(np.abs(tensor))))
    if not np.allclose(tensor, tensor.T, rtol=1.0e-9, atol=1.0e-10 * scale):
        raise ValueError(f"{name} must be symmetric.")
    tensor = 0.5 * (tensor + tensor.T)
    principal = np.linalg.eigvalsh(tensor)
    tolerance = 1.0e-9 * scale
    if principal[0] < -tolerance:
        raise ValueError(f"{name} must be positive semidefinite.")
    if principal[2] > principal[0] + principal[1] + tolerance:
        raise ValueError(f"{name} violates the principal-moment triangle inequality.")
    return tensor


def _optional_mass_limit(value: Any, name: str, *, allow_zero: bool = False) -> float | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=float)
    if array.shape != ():
        raise ValueError(f"{name} must be a scalar or None.")
    result = float(array)
    lower_ok = result >= 0.0 if allow_zero else result > 0.0
    if not np.isfinite(result) or not lower_ok:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}.")
    return result


def _parallel_axis(mass: float, displacement: np.ndarray) -> np.ndarray:
    return float(mass) * (
        float(displacement @ displacement) * _IDENTITY
        - np.outer(displacement, displacement)
    )


def _validated_paths(values: Sequence[str], name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of component paths.")
    result = tuple(values)
    if any(not isinstance(path, str) or not path.strip() for path in result):
        raise ValueError(f"{name} must contain non-empty component paths.")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicate paths.")
    return result


@dataclass(frozen=True)
class MassElement:
    """One rigid-equivalent mass element in vehicle body axes.

    The inertia tensor is about this element's own CG and expressed in common
    vehicle body axes. The CG is global in the vehicle body frame.
    """

    tag: str
    mass_kg: float
    center_of_gravity_m: tuple[float, float, float]
    inertia_tensor_kg_m2: tuple[tuple[float, float, float], ...]
    category: str = "component"

    def __post_init__(self) -> None:
        if not isinstance(self.tag, str) or not self.tag.strip():
            raise ValueError("MassElement.tag must be a non-empty string.")
        if not isinstance(self.category, str) or not self.category.strip():
            raise ValueError("MassElement.category must be a non-empty string.")
        mass = float(self.mass_kg)
        if not np.isfinite(mass) or mass <= 0.0:
            raise ValueError("MassElement.mass_kg must be finite and positive.")
        center = _vector3(self.center_of_gravity_m, "MassElement.center_of_gravity_m")
        tensor = _inertia_tensor(
            self.inertia_tensor_kg_m2, "MassElement.inertia_tensor_kg_m2"
        )
        object.__setattr__(self, "mass_kg", mass)
        object.__setattr__(self, "center_of_gravity_m", tuple(float(v) for v in center))
        object.__setattr__(
            self,
            "inertia_tensor_kg_m2",
            tuple(tuple(float(v) for v in row) for row in tensor),
        )


def _aggregate_elements(tag: str, elements: Sequence[MassElement]) -> MassElement:
    if not elements:
        raise ValueError("Cannot aggregate an empty mass-element group.")
    mass = float(sum(element.mass_kg for element in elements))
    if not np.isfinite(mass) or mass <= 0.0:
        raise ValueError("An aggregated mass-element group must have positive mass.")
    first_moment = sum(
        (element.mass_kg * np.asarray(element.center_of_gravity_m) for element in elements),
        start=np.zeros(3, dtype=float),
    )
    center = first_moment / mass
    tensor = _ZERO_TENSOR.copy()
    for element in elements:
        element_center = np.asarray(element.center_of_gravity_m, dtype=float)
        tensor += np.asarray(element.inertia_tensor_kg_m2, dtype=float)
        tensor += _parallel_axis(element.mass_kg, element_center - center)
    categories = {element.category for element in elements}
    category = next(iter(categories)) if len(categories) == 1 else "mixed"
    return MassElement(
        tag=tag,
        mass_kg=mass,
        center_of_gravity_m=tuple(center),
        inertia_tensor_kg_m2=tuple(tuple(float(v) for v in row) for row in tensor),
        category=category,
    )


@dataclass(frozen=True)
class MassPropertiesInventory:
    """Native endpoint inventory after RCAIDE weight buildup.

    Components listed in preserve_component_paths are intentionally excluded
    (normally dynamic payload and propellant masses retained in Mission).
    """

    elements: tuple[MassElement, ...]
    source_tag: str
    preserve_component_paths: tuple[str, ...] = ()
    max_takeoff_mass_kg: float | None = None
    max_payload_mass_kg: float | None = None
    max_fuel_mass_kg: float | None = None

    def __post_init__(self) -> None:
        elements = tuple(self.elements)
        if not elements or any(not isinstance(item, MassElement) for item in elements):
            raise ValueError("MassPropertiesInventory requires MassElement entries.")
        if len({item.tag for item in elements}) != len(elements):
            raise ValueError("Mass inventory element paths must be unique.")
        if not isinstance(self.source_tag, str) or not self.source_tag.strip():
            raise ValueError("source_tag must be a non-empty string.")
        object.__setattr__(self, "elements", elements)
        object.__setattr__(
            self, "preserve_component_paths",
            _validated_paths(self.preserve_component_paths, "preserve_component_paths"),
        )
        object.__setattr__(
            self, "max_takeoff_mass_kg",
            _optional_mass_limit(self.max_takeoff_mass_kg, "max_takeoff_mass_kg"),
        )
        object.__setattr__(
            self, "max_payload_mass_kg",
            _optional_mass_limit(self.max_payload_mass_kg, "max_payload_mass_kg", allow_zero=True),
        )
        object.__setattr__(
            self, "max_fuel_mass_kg",
            _optional_mass_limit(self.max_fuel_mass_kg, "max_fuel_mass_kg", allow_zero=True),
        )

    @property
    def operating_empty_mass_kg(self) -> float:
        return float(sum(element.mass_kg for element in self.elements))

    @property
    def center_of_gravity_m(self) -> tuple[float, float, float]:
        return _aggregate_elements("inventory_total", self.elements).center_of_gravity_m

    @property
    def inertia_tensor_kg_m2(self) -> tuple[tuple[float, float, float], ...]:
        return _aggregate_elements("inventory_total", self.elements).inertia_tensor_kg_m2


@dataclass(frozen=True)
class MassElementCorrespondence:
    """Explicit source/target component grouping for a topology transition.

    Groups can express one-to-one, one-to-many or many-to-one mappings. The
    grouped components are reduced to an equivalent rigid mass element at
    each endpoint before mass, first moment and inertia are interpolated.
    """

    tag: str
    source_tags: tuple[str, ...]
    target_tags: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.tag, str) or not self.tag.strip():
            raise ValueError("correspondence tag must be a non-empty string.")
        source = _validated_paths(self.source_tags, "source_tags")
        target = _validated_paths(self.target_tags, "target_tags")
        if not source or not target:
            raise ValueError("A correspondence must contain source and target paths.")
        object.__setattr__(self, "source_tags", source)
        object.__setattr__(self, "target_tags", target)


@dataclass(frozen=True)
class LayoutMassProperties:
    """A complete layout-specific OEW mass model ready for RCAIDE installation."""

    elements: tuple[MassElement, ...]
    replace_component_paths: tuple[str, ...]
    preserve_component_paths: tuple[str, ...] = ()
    max_takeoff_mass_kg: float | None = None
    max_payload_mass_kg: float | None = None
    max_fuel_mass_kg: float | None = None
    layout_fraction: float | None = None

    def __post_init__(self) -> None:
        elements = tuple(self.elements)
        if not elements or any(not isinstance(item, MassElement) for item in elements):
            raise ValueError("LayoutMassProperties requires MassElement entries.")
        if len({item.tag for item in elements}) != len(elements):
            raise ValueError("Layout mass element tags must be unique.")
        replace_paths = _validated_paths(
            self.replace_component_paths, "replace_component_paths"
        )
        preserve_paths = _validated_paths(
            self.preserve_component_paths, "preserve_component_paths"
        )
        if not replace_paths:
            raise ValueError(
                "replace_component_paths must explicitly identify the native component masses replaced."
            )
        overlap = set(replace_paths).intersection(preserve_paths)
        if overlap:
            raise ValueError(
                f"Components cannot be both replaced and preserved: {sorted(overlap)}."
            )
        fraction = self.layout_fraction
        if fraction is not None:
            fraction = float(fraction)
            if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
                raise ValueError("layout_fraction must lie in [0, 1].")
        object.__setattr__(self, "elements", elements)
        object.__setattr__(self, "replace_component_paths", replace_paths)
        object.__setattr__(self, "preserve_component_paths", preserve_paths)
        object.__setattr__(
            self, "max_takeoff_mass_kg",
            _optional_mass_limit(self.max_takeoff_mass_kg, "max_takeoff_mass_kg"),
        )
        object.__setattr__(
            self, "max_payload_mass_kg",
            _optional_mass_limit(self.max_payload_mass_kg, "max_payload_mass_kg", allow_zero=True),
        )
        object.__setattr__(
            self, "max_fuel_mass_kg",
            _optional_mass_limit(self.max_fuel_mass_kg, "max_fuel_mass_kg", allow_zero=True),
        )
        object.__setattr__(self, "layout_fraction", fraction)
        if (
            self.max_takeoff_mass_kg is not None
            and self.max_takeoff_mass_kg < self.operating_empty_mass_kg
        ):
            raise ValueError("max_takeoff_mass_kg cannot be below operating empty mass.")

    @property
    def operating_empty_mass_kg(self) -> float:
        return float(sum(element.mass_kg for element in self.elements))

    @property
    def center_of_gravity_m(self) -> tuple[float, float, float]:
        return _aggregate_elements("layout_total", self.elements).center_of_gravity_m

    @property
    def inertia_tensor_kg_m2(self) -> tuple[tuple[float, float, float], ...]:
        return _aggregate_elements("layout_total", self.elements).inertia_tensor_kg_m2


@dataclass(frozen=True)
class MassPropertiesInstallation:
    """Audit record returned after installing a layout mass model on a Vehicle."""

    installed_component_tags: tuple[str, ...]
    replaced_component_paths: tuple[str, ...]
    preserved_component_paths: tuple[str, ...]
    operating_empty_mass_kg: float
    takeoff_mass_kg: float | None


def _blend_elements(
    tag: str, source: MassElement, target: MassElement, fraction: float
) -> MassElement | None:
    alpha = float(fraction)
    mass = (1.0 - alpha) * source.mass_kg + alpha * target.mass_kg
    if mass <= 1.0e-14:
        return None
    source_cg = np.asarray(source.center_of_gravity_m, dtype=float)
    target_cg = np.asarray(target.center_of_gravity_m, dtype=float)
    center = (
        (1.0 - alpha) * source.mass_kg * source_cg
        + alpha * target.mass_kg * target_cg
    ) / mass
    source_tensor = np.asarray(source.inertia_tensor_kg_m2, dtype=float)
    target_tensor = np.asarray(target.inertia_tensor_kg_m2, dtype=float)
    tensor = (
        (1.0 - alpha)
        * (source_tensor + _parallel_axis(source.mass_kg, source_cg - center))
        + alpha
        * (target_tensor + _parallel_axis(target.mass_kg, target_cg - center))
    )
    category = source.category if source.category == target.category else "mixed"
    return MassElement(
        tag=tag,
        mass_kg=mass,
        center_of_gravity_m=tuple(center),
        inertia_tensor_kg_m2=tuple(tuple(float(v) for v in row) for row in tensor),
        category=category,
    )


def _lifecycle_element(
    element: MassElement, fraction: float, *, source_only: bool
) -> MassElement | None:
    scale = 1.0 - fraction if source_only else fraction
    mass = element.mass_kg * scale
    if mass <= 1.0e-14:
        return None
    tensor = np.asarray(element.inertia_tensor_kg_m2, dtype=float) * scale
    prefix = "source_lifecycle" if source_only else "target_lifecycle"
    return MassElement(
        tag=f"{prefix}:{element.tag}",
        mass_kg=mass,
        center_of_gravity_m=element.center_of_gravity_m,
        inertia_tensor_kg_m2=tuple(tuple(float(v) for v in row) for row in tensor),
        category=element.category,
    )


def _interpolate_optional_limit(a: float | None, b: float | None, fraction: float) -> float | None:
    if a is None or b is None:
        return None
    return float((1.0 - fraction) * a + fraction * b)


def interpolate_layout_mass_properties(
    source: MassPropertiesInventory,
    target: MassPropertiesInventory,
    fraction: float,
    *,
    correspondences: Sequence[MassElementCorrespondence] = (),
    allow_unmapped_lifecycle: bool = False,
    target_preserve_component_paths: Sequence[str] | None = None,
) -> LayoutMassProperties:
    """Interpolate native endpoint mass inventories using explicit topology maps.

    Identical component paths are paired automatically. Differently named
    components must be paired using MassElementCorrespondence. Unmapped
    mass-bearing components are rejected by default; lifecycle fade-in/fade-out
    must be explicitly enabled for a conceptual-design study.
    """

    if not isinstance(source, MassPropertiesInventory) or not isinstance(
        target, MassPropertiesInventory
    ):
        raise TypeError("source and target must be MassPropertiesInventory objects.")
    alpha = float(fraction)
    if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("fraction must be finite and lie in [0, 1].")
    if not isinstance(allow_unmapped_lifecycle, bool):
        raise TypeError("allow_unmapped_lifecycle must be boolean.")
    if isinstance(correspondences, (str, bytes)) or not isinstance(correspondences, Sequence):
        raise TypeError("correspondences must be a sequence.")

    source_by_tag = {element.tag: element for element in source.elements}
    target_by_tag = {element.tag: element for element in target.elements}
    used_source: set[str] = set()
    used_target: set[str] = set()
    output: list[MassElement] = []

    for correspondence in correspondences:
        if not isinstance(correspondence, MassElementCorrespondence):
            raise TypeError("correspondences must contain MassElementCorrespondence objects.")
        source_tags = set(correspondence.source_tags)
        target_tags = set(correspondence.target_tags)
        if not source_tags.issubset(source_by_tag):
            raise KeyError(f"Unknown source mass paths: {sorted(source_tags - set(source_by_tag))}.")
        if not target_tags.issubset(target_by_tag):
            raise KeyError(f"Unknown target mass paths: {sorted(target_tags - set(target_by_tag))}.")
        if source_tags.intersection(used_source) or target_tags.intersection(used_target):
            raise ValueError("A mass inventory element cannot appear in multiple correspondences.")
        used_source.update(source_tags)
        used_target.update(target_tags)
        source_group = _aggregate_elements(
            correspondence.tag + "_source",
            [source_by_tag[tag] for tag in correspondence.source_tags],
        )
        target_group = _aggregate_elements(
            correspondence.tag + "_target",
            [target_by_tag[tag] for tag in correspondence.target_tags],
        )
        blended = _blend_elements(correspondence.tag, source_group, target_group, alpha)
        if blended is not None:
            output.append(blended)

    common = (set(source_by_tag).intersection(target_by_tag) - used_source - used_target)
    for tag in sorted(common):
        blended = _blend_elements(tag, source_by_tag[tag], target_by_tag[tag], alpha)
        if blended is not None:
            output.append(blended)
        used_source.add(tag)
        used_target.add(tag)

    source_only = sorted(set(source_by_tag) - used_source)
    target_only = sorted(set(target_by_tag) - used_target)
    if (source_only or target_only) and not allow_unmapped_lifecycle:
        raise ValueError(
            "Unmapped mass-bearing components require explicit correspondences or "
            f"allow_unmapped_lifecycle=True; source-only={source_only}, target-only={target_only}."
        )
    for tag in source_only:
        item = _lifecycle_element(source_by_tag[tag], alpha, source_only=True)
        if item is not None:
            output.append(item)
    for tag in target_only:
        item = _lifecycle_element(target_by_tag[tag], alpha, source_only=False)
        if item is not None:
            output.append(item)
    if not output:
        raise ValueError("The interpolated layout contains no positive-mass elements.")

    preserve_paths = (
        target.preserve_component_paths
        if target_preserve_component_paths is None
        else _validated_paths(target_preserve_component_paths, "target_preserve_component_paths")
    )
    return LayoutMassProperties(
        elements=tuple(output),
        replace_component_paths=tuple(element.tag for element in target.elements),
        preserve_component_paths=preserve_paths,
        max_takeoff_mass_kg=_interpolate_optional_limit(
            source.max_takeoff_mass_kg, target.max_takeoff_mass_kg, alpha
        ),
        max_payload_mass_kg=_interpolate_optional_limit(
            source.max_payload_mass_kg, target.max_payload_mass_kg, alpha
        ),
        max_fuel_mass_kg=_interpolate_optional_limit(
            source.max_fuel_mass_kg, target.max_fuel_mass_kg, alpha
        ),
        layout_fraction=alpha,
    )


def _node_items(node: Any) -> list[tuple[str, Any]]:
    if isinstance(node, Mapping):
        return [(str(key), value) for key, value in node.items()]
    if isinstance(node, (list, tuple)):
        return [(str(index), value) for index, value in enumerate(node)]

    node_type = type(node)
    module_name = getattr(node_type, "__module__", "")
    # Class objects and some extension metaclasses can expose __module__ as
    # a descriptor rather than a string. They are not component containers.
    if not isinstance(module_name, str):
        return []
    # Mesh, compiler and accelerator objects can hold large cyclic graphs
    # and may implement dynamic __getattr__ hooks that raise non-AttributeError
    # exceptions (for example Numba IR objects raise KeyError for missing
    # attributes). They are not part of the RCAIDE component hierarchy.
    if module_name.startswith((
        "ctypes", "_ctypes", "trimesh", "pyvista", "vtk",
        "numba", "llvmlite", "jax", "jaxlib",
    )):
        return []

    # RCAIDE Data/Container classes expose keys() on the class. Looking up
    # the method on the type avoids invoking arbitrary instance __getattr__.
    keys_method = getattr(node_type, "keys", None)
    if callable(keys_method):
        try:
            return [(str(key), node[key]) for key in keys_method(node)]
        except (KeyError, TypeError, AttributeError, OSError, ImportError, RuntimeError):
            return []

    # SimpleNamespace, dataclasses and light-weight test components have a
    # regular instance dictionary. vars() avoids dynamic instance attribute
    # lookup and returns nothing for objects without a dictionary.
    try:
        attributes = vars(node)
    except (TypeError, AttributeError, OSError, ImportError, RuntimeError):
        return []
    if isinstance(attributes, dict):
        return [(str(key), value) for key, value in attributes.items()]
    return []


def _is_component(node: Any) -> bool:
    # RCAIDE Data and third-party runtime objects may implement __getattr__
    # by indexing an internal mapping. A missing attribute can therefore
    # raise KeyError (or another exception) instead of AttributeError.
    # Component detection is best-effort introspection: an unsafe foreign
    # object must be treated as a non-component, not abort inventory traversal.
    try:
        mass_properties = getattr(node, "mass_properties", None)
        origin = getattr(node, "origin", None)
        tag = getattr(node, "tag", None)
    except Exception:
        return False
    return mass_properties is not None and origin is not None and isinstance(tag, str)


def discover_dynamic_mass_component_paths(vehicle: Any) -> tuple[str, ...]:
    """Find native payload/fuel component paths excluded from RCAIDE OEW CG.

    RCAIDE's own mass-property recursion treats Cabin and Cargo_Bay components
    as payload and Propellant components as fuel. Those exact component types
    are therefore preserved as native dynamic masses by default. The class
    name fallback keeps the discovery helper usable with light-weight test
    doubles when RCAIDE is not installed.
    """

    if vehicle is None:
        raise TypeError("vehicle must be a native RCAIDE Vehicle.")
    dynamic_names = {"Cabin", "Cargo_Bay", "Propellant"}
    found: list[str] = []
    visited_nodes: set[int] = set()

    def walk(node: Any, path: str) -> None:
        if node is None or isinstance(node, (str, bytes, int, float, bool, np.ndarray)):
            return
        node_id = id(node)
        if node_id in visited_nodes:
            return
        children = _node_items(node)
        if not children:
            return
        visited_nodes.add(node_id)
        # RCAIDE reference fuels (for example Jet_A) are concrete
        # subclasses of Propellant rather than instances named Propellant.
        # Match the full MRO so fuel mass is preserved just like payload.
        if _is_component(node) and any(
            base.__name__ in dynamic_names for base in type(node).__mro__
        ):
            found.append(path)
            return
        for key, child in children:
            if key in ("mass_properties", "volume_properties"):
                continue
            child_path = f"{path}.{key}" if path else key
            walk(child, child_path)

    for key, child in _node_items(vehicle):
        if key in ("mass_properties", "volume_properties"):
            continue
        walk(child, key)
    return tuple(sorted(found))


def _scalar_component_mass(value: Any, path: str) -> float:
    if value is None:
        return 0.0
    array = np.asarray(value, dtype=float)
    if array.shape != ():
        raise ValueError(f"{path} mass must be scalar.")
    mass = float(array)
    if not np.isfinite(mass) or mass < 0.0:
        raise ValueError(f"{path} mass must be finite and non-negative.")
    return mass


def extract_rcaide_mass_inventory(
    vehicle: Any,
    *,
    preserve_component_paths: Sequence[str] | None = None,
) -> MassPropertiesInventory:
    """Extract native component masses, CGs and inertia tensors.

    The extraction follows the RCAIDE component hierarchy and uses the same
    component-CG plus origin convention as its native mass-property routines.
    When preserve_component_paths is omitted, RCAIDE Cabin, Cargo_Bay and
    Propellant components are discovered automatically and skipped with their
    subtrees. Pass an explicit sequence (including an empty sequence) to
    override that behavior. Run native geometry, weight and CG/MOI buildup
    before calling this function.
    """

    if vehicle is None:
        raise TypeError("vehicle must be a native RCAIDE Vehicle.")
    preserve = (
        discover_dynamic_mass_component_paths(vehicle)
        if preserve_component_paths is None
        else _validated_paths(preserve_component_paths, "preserve_component_paths")
    )
    preserve_set = set(preserve)
    found_components: set[str] = set()
    elements: list[MassElement] = []
    visited_nodes: set[int] = set()

    def walk(node: Any, path: str) -> None:
        if node is None or isinstance(node, (str, bytes, int, float, bool, np.ndarray)):
            return
        if path in preserve_set:
            if not _is_component(node):
                raise TypeError(f"Preserved path {path!r} is not an RCAIDE component.")
            found_components.add(path)
            visited_nodes.add(id(node))
            return

        node_id = id(node)
        if node_id in visited_nodes:
            return
        children = _node_items(node)
        if not children:
            return
        visited_nodes.add(node_id)

        if _is_component(node):
            found_components.add(path)
            mass_properties = node.mass_properties
            mass = _scalar_component_mass(getattr(mass_properties, "mass", 0.0), path)
            if mass > 0.0:
                local_cg = _vector3(
                    getattr(mass_properties, "center_of_gravity", (0.0, 0.0, 0.0)),
                    f"{path} center_of_gravity",
                )
                origin = _vector3(getattr(node, "origin"), f"{path} origin")
                global_cg = local_cg + origin
                if bool(getattr(node, "yz_plane_symmetric", False)):
                    global_cg[0] = 0.0
                if bool(getattr(node, "xz_plane_symmetric", False)):
                    global_cg[1] = 0.0
                if bool(getattr(node, "xy_plane_symmetric", False)):
                    global_cg[2] = 0.0
                moi = getattr(mass_properties, "moments_of_inertia", None)
                tensor = _ZERO_TENSOR if moi is None else getattr(moi, "tensor", _ZERO_TENSOR)
                validated_tensor = _inertia_tensor(tensor, f"{path} inertia tensor")
                elements.append(
                    MassElement(
                        tag=path,
                        mass_kg=mass,
                        center_of_gravity_m=tuple(global_cg),
                        inertia_tensor_kg_m2=tuple(
                            tuple(float(v) for v in row) for row in validated_tensor
                        ),
                        category=type(node).__name__,
                    )
                )

        for key, child in children:
            if key in ("mass_properties", "volume_properties"):
                continue
            child_path = f"{path}.{key}" if path else key
            walk(child, child_path)

    for key, child in _node_items(vehicle):
        if key in ("mass_properties", "volume_properties"):
            continue
        walk(child, key)

    missing_preserved = preserve_set - found_components
    if missing_preserved:
        raise KeyError(f"Preserved component paths were not found: {sorted(missing_preserved)}.")
    if not elements:
        raise ValueError("The RCAIDE Vehicle contains no positive-mass components to inventory.")

    vehicle_mass = getattr(vehicle, "mass_properties", None)
    return MassPropertiesInventory(
        elements=tuple(elements),
        source_tag=str(getattr(vehicle, "tag", "vehicle")),
        preserve_component_paths=preserve,
        max_takeoff_mass_kg=getattr(vehicle_mass, "max_takeoff", None),
        max_payload_mass_kg=getattr(vehicle_mass, "max_payload", None),
        max_fuel_mass_kg=getattr(vehicle_mass, "max_fuel", None),
    )


def _resolve_path(root: Any, path: str) -> Any:
    current = root
    for part in path.split("."):
        try:
            current = current[part]
        except (KeyError, TypeError, AttributeError, IndexError):
            try:
                current = getattr(current, part)
            except AttributeError as error:
                raise KeyError(f"Cannot resolve RCAIDE component path {path!r}.") from error
    return current


def _remove_installed_mass_components(container: Any) -> None:
    keys = getattr(container, "keys", None)
    if not callable(keys):
        raise TypeError("vehicle.systems must expose a component-container keys() method.")
    for key in list(keys()):
        try:
            component = container[key]
        except (KeyError, TypeError):
            continue
        if str(getattr(component, "tag", "")).startswith(_LAYOUT_MASS_TAG_PREFIX):
            del container[key]


def install_layout_mass_properties(
    vehicle: Any,
    model: LayoutMassProperties,
    *,
    component_factory: Any = None,
) -> MassPropertiesInstallation:
    """Replace selected native masses with layout-specific OEW elements.

    Replacement paths are zeroed in place. Preserved payload/fuel paths remain
    native and continue to contribute to Mission mass, CG and inertia.
    Equivalent elements are appended under vehicle.systems as inert RCAIDE
    Systems components, so upstream mass-property routines include them.
    """

    if vehicle is None:
        raise TypeError("vehicle must be a native RCAIDE Vehicle.")
    if not isinstance(model, LayoutMassProperties):
        raise TypeError("model must be a LayoutMassProperties object.")
    if component_factory is None:
        try:
            import RCAIDE
            component_factory = RCAIDE.Library.Components.Powertrain.Systems.Systems
        except ImportError as error:
            raise ImportError(
                "Installing layout mass properties requires the pinned RCAIDE_LEADS submodule."
            ) from error
    if not callable(component_factory):
        raise TypeError("component_factory must be callable.")

    for path in model.replace_component_paths:
        if not _is_component(_resolve_path(vehicle, path)):
            raise TypeError(f"Replacement path {path!r} is not an RCAIDE component.")
    for path in model.preserve_component_paths:
        if not _is_component(_resolve_path(vehicle, path)):
            raise TypeError(f"Preserved path {path!r} is not an RCAIDE component.")

    systems = getattr(vehicle, "systems", None)
    if systems is None or not callable(getattr(systems, "append", None)):
        raise TypeError("vehicle.systems must be an appendable RCAIDE component container.")
    vehicle_mass = getattr(vehicle, "mass_properties", None)
    if vehicle_mass is None:
        raise TypeError("vehicle.mass_properties is required.")

    max_takeoff = (
        model.max_takeoff_mass_kg
        if model.max_takeoff_mass_kg is not None
        else _optional_mass_limit(getattr(vehicle_mass, "max_takeoff", None), "vehicle.max_takeoff")
    )
    if max_takeoff is None:
        raise ValueError("A finite maximum takeoff mass is required for native Mission evaluation.")
    payload = _optional_mass_limit(
        getattr(vehicle_mass, "payload", 0.0), "vehicle.payload", allow_zero=True
    ) or 0.0
    fuel = _optional_mass_limit(
        getattr(vehicle_mass, "fuel", 0.0), "vehicle.fuel", allow_zero=True
    ) or 0.0
    if model.max_payload_mass_kg is not None and payload > model.max_payload_mass_kg + 1.0e-8:
        raise ValueError("Current payload exceeds the layout model's maximum payload.")
    if model.max_fuel_mass_kg is not None and fuel > model.max_fuel_mass_kg + 1.0e-8:
        raise ValueError("Current fuel load exceeds the layout model's maximum fuel.")
    takeoff = model.operating_empty_mass_kg + payload + fuel
    if takeoff > max_takeoff + 1.0e-8:
        raise ValueError(
            f"Layout mass model takeoff mass {takeoff:.6g} kg exceeds MTOW {max_takeoff:.6g} kg."
        )

    _remove_installed_mass_components(systems)
    for path in model.replace_component_paths:
        component = _resolve_path(vehicle, path)
        component.mass_properties.mass = 0.0
        moi = getattr(component.mass_properties, "moments_of_inertia", None)
        if moi is not None and hasattr(moi, "tensor"):
            moi.tensor = _ZERO_TENSOR.copy()

    installed_tags: list[str] = []
    for index, element in enumerate(model.elements):
        component = component_factory()
        if not _is_component(component):
            raise TypeError("component_factory must return an RCAIDE Component with mass_properties and origin.")
        tag = f"{_LAYOUT_MASS_TAG_PREFIX}{index:03d}"
        component.tag = tag
        component.origin = np.asarray(element.center_of_gravity_m, dtype=float).reshape(1, 3).tolist()
        component.mass_properties.mass = float(element.mass_kg)
        component.mass_properties.center_of_gravity = [[0.0, 0.0, 0.0]]
        component.mass_properties.moments_of_inertia.tensor = np.asarray(
            element.inertia_tensor_kg_m2, dtype=float
        ).copy()
        if hasattr(component.mass_properties.moments_of_inertia, "center"):
            component.mass_properties.moments_of_inertia.center = np.zeros(3, dtype=float)
        for flag in ("xz_plane_symmetric", "yz_plane_symmetric", "xy_plane_symmetric"):
            if hasattr(component, flag):
                setattr(component, flag, False)
        if hasattr(component, "active"):
            component.active = False
        if hasattr(component, "power_draw"):
            component.power_draw = 0.0
        systems.append(component)
        installed_tags.append(tag)

    vehicle_mass.operating_empty = model.operating_empty_mass_kg
    vehicle_mass.max_takeoff = max_takeoff
    vehicle_mass.center_of_gravity = np.asarray(
        model.center_of_gravity_m, dtype=float
    ).reshape(1, 3).tolist()
    vehicle_mass.moments_of_inertia.tensor = np.asarray(
        model.inertia_tensor_kg_m2, dtype=float
    ).copy()
    vehicle_mass.moments_of_inertia.center = np.asarray(
        model.center_of_gravity_m, dtype=float
    ).copy()
    if model.max_payload_mass_kg is not None:
        vehicle_mass.max_payload = model.max_payload_mass_kg
        vehicle_mass.max_zero_fuel = (
            model.operating_empty_mass_kg + model.max_payload_mass_kg
        )
    if model.max_fuel_mass_kg is not None:
        vehicle_mass.max_fuel = model.max_fuel_mass_kg
    vehicle_mass.takeoff = takeoff
    if hasattr(vehicle_mass, "computed_takeoff"):
        vehicle_mass.computed_takeoff = None
    if hasattr(vehicle_mass, "computed_fuel"):
        vehicle_mass.computed_fuel = None

    return MassPropertiesInstallation(
        installed_component_tags=tuple(installed_tags),
        replaced_component_paths=model.replace_component_paths,
        preserved_component_paths=model.preserve_component_paths,
        operating_empty_mass_kg=model.operating_empty_mass_kg,
        takeoff_mass_kg=takeoff,
    )


__all__ = [
    "LayoutMassProperties",
    "MassElement",
    "MassElementCorrespondence",
    "MassPropertiesInstallation",
    "MassPropertiesInventory",
    "discover_dynamic_mass_component_paths",
    "extract_rcaide_mass_inventory",
    "install_layout_mass_properties",
    "interpolate_layout_mass_properties",
]
