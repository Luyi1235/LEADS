"""Inject fixed-topology cross-layout VLM geometry into native RCAIDE missions.

The adapter replaces only the aerodynamic/stability lattice used by RCAIDE.
The host Vehicle still supplies propulsion, mass, reference dimensions,
parasite-drag geometry and fuselage correction. It is therefore a mission
integration bridge, not a full OML/structural morphing Vehicle generator.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from types import FunctionType, MappingProxyType, SimpleNamespace
from typing import Any, Callable

import numpy as np

from ..geometry.aircraft import AircraftGeometry
from .activation_aware_vlm import (
    make_activation_aware_vlm_solver,
    panel_activation_from_patch_weights,
)
from .sectioned_vlm import VLMDistribution, sectioned_aircraft_to_vlm_distribution


@dataclass(frozen=True)
class MorphedControlSurfaceMode:
    """Endpoint-aware displacement basis for one physical control channel."""

    name: str
    basis: Any
    source_wing_tag: str
    source_surface_tag: str
    target_wing_tag: str
    target_surface_tag: str
    source_condition_name: str | None = None
    target_condition_name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Control mode name must be a non-empty string.")
        if not callable(self.basis) or not hasattr(self.basis, "patch_ids"):
            raise TypeError("Control mode basis must be callable and expose patch_ids.")
        for field in (
            "source_wing_tag", "source_surface_tag",
            "target_wing_tag", "target_surface_tag",
        ):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a non-empty string.")
        if self.source_condition_name is None:
            object.__setattr__(self, "source_condition_name", self.source_surface_tag)
        elif not isinstance(self.source_condition_name, str) or not self.source_condition_name.strip():
            raise ValueError("source_condition_name must be a non-empty string or None.")
        if self.target_condition_name is None:
            object.__setattr__(self, "target_condition_name", self.target_surface_tag)
        elif not isinstance(self.target_condition_name, str) or not self.target_condition_name.strip():
            raise ValueError("target_condition_name must be a non-empty string or None.")

    @staticmethod
    def _items(container: Any):
        return container.values() if isinstance(container, Mapping) else container

    def command_from_vehicle(self, vehicle: Any, morph_fraction: float) -> float:
        """Read the active endpoint's physical deflection in radians.

        Intermediate screening Vehicles retain the 737 control topology;
        only the exact BWB endpoint reads the target-side command.
        """
        alpha = float(morph_fraction)
        target = alpha >= 1.0 - 1.0e-12
        wing_tag = self.target_wing_tag if target else self.source_wing_tag
        surface_tag = self.target_surface_tag if target else self.source_surface_tag
        wings = getattr(vehicle, "wings", None)
        wing_matches = [
            wing for wing in self._items(wings)
            if getattr(wing, "tag", None) == wing_tag
        ]
        if len(wing_matches) != 1:
            raise ValueError(
                f"Expected one carrier wing {wing_tag!r} for control mode {self.name!r}; "
                f"found {len(wing_matches)}."
            )
        controls = getattr(wing_matches[0], "control_surfaces", None)
        surface_matches = [
            surface for surface in self._items(controls)
            if getattr(surface, "tag", None) == surface_tag
        ]
        if len(surface_matches) != 1:
            raise ValueError(
                f"Expected one carrier control surface {surface_tag!r} for mode "
                f"{self.name!r}; found {len(surface_matches)}."
            )
        value = np.asarray(getattr(surface_matches[0], "deflection", np.nan), dtype=float)
        if value.size != 1 or not np.all(np.isfinite(value)):
            raise ValueError(
                f"Carrier control command for mode {self.name!r} must be one finite scalar."
            )
        return float(value.reshape(-1)[0])

    def commands_from_conditions(self, conditions: Any, morph_fraction: float) -> np.ndarray:
        """Read the segment's assigned control unknown from its operating conditions."""
        alpha = float(morph_fraction)
        target = alpha >= 1.0 - 1.0e-12
        channel = self.target_condition_name if target else self.source_condition_name
        controls = getattr(conditions, "control_surfaces", None)
        surface = getattr(controls, channel, None)
        if surface is None or not hasattr(surface, "deflection"):
            raise ValueError(
                f"Mission conditions are missing control channel {channel!r} "
                f"for mode {self.name!r}."
            )
        values = np.asarray(surface.deflection, dtype=float).reshape(-1)
        if values.size < 1 or not np.all(np.isfinite(values)):
            raise ValueError(
                f"Mission condition command for mode {self.name!r} must be finite and non-empty."
            )
        return values.copy()

    def command_from_conditions(self, conditions: Any, morph_fraction: float) -> float:
        values = self.commands_from_conditions(conditions, morph_fraction)
        if not np.allclose(values, values[0], rtol=0.0, atol=1.0e-8):
            raise NotImplementedError(
                f"Mission control mode {self.name!r} currently requires one segment-constant command."
            )
        return float(values[0])


@dataclass(frozen=True)
class MorphedMissionVLMInstallation:
    morph_fraction: float
    patch_order: tuple[str, ...]
    patch_activation_weights: Mapping[str, float]
    aerodynamic_analysis_count: int
    stability_analysis_count: int
    _aerodynamic_calls: list[int]
    _stability_calls: list[int]
    _control_command_history: list[Mapping[str, float]]

    def __post_init__(self):
        object.__setattr__(
            self, "patch_activation_weights",
            MappingProxyType(dict(self.patch_activation_weights)),
        )

    @property
    def aerodynamic_vlm_calls(self) -> int:
        return int(self._aerodynamic_calls[0])

    @property
    def stability_vlm_calls(self) -> int:
        return int(self._stability_calls[0])

    @property
    def control_command_history(self) -> tuple[Mapping[str, float], ...]:
        return tuple(MappingProxyType(dict(item)) for item in self._control_command_history)


def build_morphed_vlm_distribution(
    transition: Any,
    morph_fraction: float,
    *,
    n_cases: int = 1,
    patch_order: Sequence[str] | None = None,
    include_roles: Sequence[str] | None = None,
    control_surface_modes: Mapping[str, MorphedControlSurfaceMode] | None = None,
    control_commands: Mapping[str, float] | None = None,
) -> VLMDistribution:
    """Create a native-compatible VLM lattice and panel activation for a morph state."""
    alpha = float(morph_fraction)
    if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("morph_fraction must be finite and lie in [0, 1].")
    if isinstance(n_cases, bool) or int(n_cases) != n_cases or n_cases < 1:
        raise ValueError("n_cases must be a positive integer.")
    source = getattr(transition, "source", None)
    evaluate = getattr(transition, "evaluate", None)
    if not isinstance(source, AircraftGeometry) or not callable(evaluate):
        raise TypeError("transition must expose an AircraftGeometry source and evaluate().")

    state = evaluate(alpha)
    canonical_ids = tuple(source.patch_ids if patch_order is None else patch_order)
    if len(canonical_ids) != len(source.patch_ids) or set(canonical_ids) != set(source.patch_ids):
        raise ValueError("patch_order must contain every canonical patch exactly once.")
    ids = canonical_ids
    if include_roles is not None:
        roles = tuple(include_roles)
        if not roles or any(not isinstance(role, str) or not role for role in roles):
            raise ValueError("include_roles must be a non-empty sequence of role names.")
        ids = tuple(pid for pid in ids if source.patches[pid].role in set(roles))
        if not ids:
            raise ValueError("include_roles selected no patches.")

    geometry = AircraftGeometry(
        {pid: source.patches[pid] for pid in ids},
        name=f"{source.name}_morph_{alpha:.6f}",
    )
    points = {pid: np.asarray(state.points[pid], dtype=float) for pid in ids}
    weights = {pid: state.activation_weights[pid] for pid in ids}
    modes = dict(control_surface_modes or {})
    commands = dict(control_commands or {})
    if set(commands) - set(modes):
        raise ValueError("control_commands references a mode absent from control_surface_modes.")
    for mode_name, mode in modes.items():
        if not isinstance(mode, MorphedControlSurfaceMode):
            raise TypeError("control_surface_modes values must be MorphedControlSurfaceMode objects.")
        if mode_name != mode.name:
            raise ValueError("control_surface_modes keys must match each mode's name.")
        if set(mode.basis.patch_ids) != set(source.patch_ids):
            raise ValueError(
                f"Control mode {mode_name!r} must cover the complete canonical patch inventory."
            )
        command = float(commands.get(mode_name, 0.0))
        if not np.isfinite(command):
            raise ValueError(f"Control command {mode_name!r} must be finite.")
        displacement = mode.basis(alpha, np)
        if not isinstance(displacement, Mapping) or set(displacement) != set(source.patch_ids):
            raise ValueError(f"Control mode {mode_name!r} returned an invalid patch mapping.")
        for pid in ids:
            delta = np.asarray(displacement[pid], dtype=float)
            if delta.shape == (1,) + points[pid].shape:
                delta = delta[0]
            if delta.shape != points[pid].shape or not np.all(np.isfinite(delta)):
                raise ValueError(
                    f"Control mode {mode_name!r} displacement for {pid!r} has an invalid shape or value."
                )
            points[pid] = points[pid] + command * delta
    distribution = sectioned_aircraft_to_vlm_distribution(
        geometry, points, n_cases=int(n_cases), patch_order=ids
    )
    activation = panel_activation_from_patch_weights(
        distribution, ids, weights
    )
    distribution["panel_activation"] = activation
    distribution["morph_fraction"] = alpha
    distribution["patch_activation_weights"] = {
        pid: float(np.asarray(weights[pid])) for pid in ids
    }
    distribution["patch_ids"] = ids
    distribution["canonical_patch_order"] = canonical_ids
    distribution["n_cases"] = int(n_cases)
    distribution["include_roles"] = None if include_roles is None else tuple(include_roles)
    distribution["control_surface_commands"] = {
        name: float(commands.get(name, 0.0)) for name in modes
    }
    return distribution


def _component_groups(
    aircraft_geometry: AircraftGeometry,
    distribution: Mapping[str, Any],
) -> tuple[list[tuple[str, list[str], bool]], np.ndarray]:
    ids = tuple(distribution.get("patch_ids", ()))
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("VLM distribution must declare unique patch_ids.")
    if set(ids) - set(aircraft_geometry.patch_ids):
        raise ValueError("VLM distribution contains patch IDs absent from AircraftGeometry.")
    areas = np.asarray(distribution["wing_areas"], dtype=float)
    if areas.ndim == 2:
        if areas.shape[0] < 1:
            raise ValueError("VLM wing_areas must contain at least one case.")
        areas = areas[0]
    if areas.shape != (len(ids),) or not np.all(np.isfinite(areas)):
        raise ValueError("VLM wing_areas must provide one finite area per patch.")

    groups: OrderedDict[str, list[str]] = OrderedDict()
    for pid in ids:
        patch = aircraft_geometry.patches[pid]
        component = patch.component_id or pid
        groups.setdefault(component, []).append(pid)

    output = []
    fuselage_seen = False
    for component, members in groups.items():
        patches = [aircraft_geometry.patches[pid] for pid in members]
        is_fuselage = all(p.role == "fuselage_vlm_surface" for p in patches)
        if any((p.role == "fuselage_vlm_surface") != is_fuselage for p in patches):
            raise ValueError(f"Component {component!r} mixes wing and fuselage lifting-plane roles.")
        if is_fuselage:
            fuselage_seen = True
            continue
        if fuselage_seen:
            raise ValueError("Fuselage lifting-plane patches must follow all wing patches.")
        symmetric = patches[0].symmetric
        if any(p.symmetric != symmetric for p in patches):
            raise ValueError(f"Component {component!r} has inconsistent symmetry metadata.")
        if symmetric:
            if len(members) != 2 or {p.side for p in patches} != {"positive", "negative"}:
                raise ValueError(
                    f"Symmetric component {component!r} must contain positive and negative patches."
                )
        elif len(members) != 1:
            raise ValueError(f"Non-symmetric component {component!r} must contain one patch.")
        group_area = float(sum(areas[ids.index(pid)] for pid in members))
        if not np.isfinite(group_area) or group_area <= 0.0:
            raise ValueError(f"Component {component!r} must have positive reference area.")
        output.append((component, members, symmetric))
    if not output:
        raise ValueError("Morphed VLM distribution contains no lifting-wing components.")
    return output, areas


def build_morphed_vlm_geometry_proxy(
    vehicle: Any,
    aircraft_geometry: AircraftGeometry,
    distribution: Mapping[str, Any],
) -> Any:
    """Build the minimal geometry object consumed by native RCAIDE VLM(VD=...)."""
    groups, areas = _component_groups(aircraft_geometry, distribution)
    ids = tuple(distribution["patch_ids"])
    wings = OrderedDict()
    for component, members, symmetric in groups:
        area = float(sum(areas[ids.index(pid)] for pid in members))
        wings[component] = SimpleNamespace(
            tag=component,
            xz_plane_symmetric=bool(symmetric),
            areas=SimpleNamespace(reference=area),
        )

    required = ("reference_area", "reference_span", "reference_chord")
    reference = {}
    for name in required:
        value = getattr(vehicle, name, None)
        if value is None:
            raise ValueError(f"Native RCAIDE carrier Vehicle is missing {name}.")
        scalar = float(np.asarray(value).reshape(-1)[0])
        if not np.isfinite(scalar) or scalar <= 0.0:
            raise ValueError(f"Native RCAIDE carrier {name} must be finite and positive.")
        reference[name] = scalar
    mass_properties = getattr(vehicle, "mass_properties", None)
    if mass_properties is None or not hasattr(mass_properties, "center_of_gravity"):
        raise ValueError("Native RCAIDE carrier Vehicle must expose mass_properties.center_of_gravity.")
    cg = np.asarray(mass_properties.center_of_gravity, dtype=float)
    if cg.size != 3 or not np.all(np.isfinite(cg)):
        raise ValueError("Carrier center_of_gravity must contain one finite 3D point.")
    return SimpleNamespace(
        **reference,
        mass_properties=SimpleNamespace(center_of_gravity=cg.reshape(1, 3).copy()),
        wings=wings,
        networks=getattr(vehicle, "networks", []),
    )


def _distribution_for_vehicle(
    transition: Any,
    morph_fraction: float,
    base_distribution: Mapping[str, Any],
    vehicle: Any,
    control_surface_modes: Mapping[str, MorphedControlSurfaceMode],
    control_commands: Mapping[str, float] | None = None,
) -> Mapping[str, Any]:
    if not control_surface_modes:
        return base_distribution
    commands = (
        dict(control_commands)
        if control_commands is not None
        else {
            name: mode.command_from_vehicle(vehicle, morph_fraction)
            for name, mode in control_surface_modes.items()
        }
    )
    n_cases = int(base_distribution["n_cases"])
    vectors = {name: np.asarray(value, dtype=float).reshape(-1)
               for name, value in commands.items()}
    if any(v.size not in (1, n_cases) or not np.all(np.isfinite(v))
           for v in vectors.values()):
        raise ValueError("Control commands must be finite scalars or one value per case.")
    if any(v.size > 1 and np.any(v != v[0]) for v in vectors.values()):
        cases = [
            _distribution_for_vehicle(
                transition, morph_fraction, {**base_distribution, "n_cases": 1},
                vehicle, control_surface_modes,
                {name: float(v[0 if v.size == 1 else i]) for name, v in vectors.items()},
            )
            for i in range(n_cases)
        ]
        combined = VLMDistribution(cases[0])
        for key, value in cases[0].items():
            if isinstance(value, np.ndarray) and value.ndim >= 2 and value.shape[0] == 1:
                combined[key] = np.concatenate([case[key] for case in cases], axis=0)
        combined["n_cases"] = n_cases
        combined["case_dependent_geometry"] = True
        combined["control_surface_commands"] = {
            name: float(v[np.argmax(np.abs(v))]) for name, v in vectors.items()
        }
        combined["control_surface_command_histories"] = {
            name: np.broadcast_to(v, (n_cases,)).copy() for name, v in vectors.items()
        }
        return combined
    commands = {name: float(v[0]) for name, v in vectors.items()}
    return build_morphed_vlm_distribution(
        transition,
        morph_fraction,
        n_cases=n_cases,
        patch_order=tuple(base_distribution.get(
            "canonical_patch_order", base_distribution["patch_ids"]
        )),
        include_roles=base_distribution.get("include_roles"),
        control_surface_modes=control_surface_modes,
        control_commands=commands,
    )


def _clone_function(function: Any, globals_override: Mapping[str, Any]) -> FunctionType:
    if not isinstance(function, FunctionType):
        raise TypeError("RCAIDE VLM evaluation hooks must be Python functions.")
    namespace = dict(function.__globals__)
    namespace.update(globals_override)
    clone = FunctionType(
        function.__code__, namespace, name=function.__name__,
        argdefs=function.__defaults__, closure=function.__closure__,
    )
    clone.__kwdefaults__ = function.__kwdefaults__
    clone.__annotations__ = dict(getattr(function, "__annotations__", {}))
    return clone


def make_morphed_vlm_compute(
    native_compute: Callable[..., Any],
    aircraft_geometry: AircraftGeometry,
    distribution: Mapping[str, Any],
    *,
    vlm_solver_factory: Callable[[Callable[..., Any]], Callable[..., Any]] = make_activation_aware_vlm_solver,
    call_counter: list[int] | None = None,
    transition: Any | None = None,
    morph_fraction: float | None = None,
    control_surface_modes: Mapping[str, MorphedControlSurfaceMode] | None = None,
    command_history: list[Mapping[str, float]] | None = None,
) -> Callable[..., Any]:
    """Clone RCAIDE evaluate_no_surrogate with a bound activation-aware native VLM."""
    if not isinstance(native_compute, FunctionType):
        raise TypeError("native_compute must be the native RCAIDE evaluate_no_surrogate function.")
    native_vlm = native_compute.__globals__.get("VLM")
    if not isinstance(native_vlm, FunctionType):
        raise TypeError("Native RCAIDE aerodynamic evaluator does not expose its VLM function.")
    solver = vlm_solver_factory(native_vlm)
    if not callable(solver):
        raise TypeError("vlm_solver_factory must return a callable VLM solver.")
    modes = dict(control_surface_modes or {})
    if modes and (transition is None or morph_fraction is None):
        raise ValueError("Dynamic control modes require transition and morph_fraction.")
    call_state: dict[str, int | None] = {"primary_conditions_id": None}

    def bound_vlm(conditions: Any, settings: Any, vehicle: Any, VD: Any = None) -> Any:
        del VD
        if call_counter is not None:
            call_counter[0] += 1
        primary = (
            call_state["primary_conditions_id"] is not None
            and id(conditions) == call_state["primary_conditions_id"]
        )
        commands = (
            {
                name: mode.commands_from_conditions(conditions, float(morph_fraction))
                for name, mode in modes.items()
            }
            if primary else None
        )
        current_distribution = (
            _distribution_for_vehicle(
                transition, float(morph_fraction), distribution, vehicle, modes,
                control_commands=commands,
            )
            if modes else distribution
        )
        if command_history is not None and modes:
            history_item = dict(current_distribution["control_surface_commands"])
            history_item["__primary_conditions__"] = 1.0 if primary else 0.0
            command_history.append(history_item)
        proxy = build_morphed_vlm_geometry_proxy(
            vehicle, aircraft_geometry, current_distribution
        )
        return solver(conditions, settings, proxy, VD=current_distribution)

    cloned_compute = _clone_function(native_compute, {"VLM": bound_vlm})

    def morphed_compute(state: Any, settings: Any, vehicle: Any) -> Any:
        primary_conditions = getattr(state, "conditions", None)
        call_state["primary_conditions_id"] = (
            id(primary_conditions) if primary_conditions is not None else None
        )
        return cloned_compute(state, settings, vehicle)

    morphed_compute.__name__ = native_compute.__name__
    morphed_compute.__doc__ = native_compute.__doc__
    return morphed_compute


def _make_morphed_neutral_point_initializer(
    stability: Any,
    aircraft_geometry: AircraftGeometry,
    distribution: Mapping[str, Any],
    *,
    vlm_solver_factory: Callable[[Callable[..., Any]], Callable[..., Any]],
    call_counter: list[int],
) -> Callable[..., Any]:
    original_initialize = stability.initialize
    initializer_function = getattr(original_initialize, "__func__", original_initialize)
    neutral_point_function = getattr(initializer_function, "__globals__", {}).get(
        "compute_neutral_point"
    )
    if not isinstance(neutral_point_function, FunctionType):
        raise TypeError("Native RCAIDE stability initializer does not expose compute_neutral_point.")
    native_vlm = neutral_point_function.__globals__.get("VLM")
    if not isinstance(native_vlm, FunctionType):
        raise TypeError("Native RCAIDE neutral-point routine does not expose its VLM function.")
    solver = vlm_solver_factory(native_vlm)

    def bound_vlm(conditions: Any, settings: Any, vehicle: Any, VD: Any = None) -> Any:
        del VD
        call_counter[0] += 1
        # RCAIDE computes the neutral point on a clean-wing copy with control
        # surfaces stripped. Static stability is therefore evaluated on the
        # zero-deflection morph lattice, not through the mission control modes.
        proxy = build_morphed_vlm_geometry_proxy(
            vehicle, aircraft_geometry, distribution
        )
        return solver(conditions, settings, proxy, VD=distribution)

    neutral_globals = dict(neutral_point_function.__globals__)
    neutral_globals["VLM"] = bound_vlm
    slope_function = neutral_globals.get("pitching_moment_slope")
    if not isinstance(slope_function, FunctionType):
        raise TypeError("Native RCAIDE neutral-point routine has no pitching_moment_slope helper.")
    neutral_globals["pitching_moment_slope"] = _clone_function(
        slope_function, {"VLM": bound_vlm}
    )
    morphed_neutral_point = _clone_function(neutral_point_function, neutral_globals)

    def initialize(vehicle: Any) -> None:
        if not bool(getattr(stability.settings, "compute_neutral_point", True)):
            raise ValueError(
                "Morphed Mission stability requires RCAIDE compute_neutral_point=True."
            )
        working_vehicle = deepcopy(vehicle)
        morphed_neutral_point(stability, working_vehicle)
        vehicle.neutral_point = working_vehicle.neutral_point

    return initialize


def install_morphed_vlm_on_mission(
    mission: Any,
    transition: Any,
    morph_fraction: float,
    *,
    patch_order: Sequence[str] | None = None,
    patch_stability: bool = True,
    vlm_solver_factory: Callable[[Callable[..., Any]], Callable[..., Any]] = make_activation_aware_vlm_solver,
    control_surface_modes: Mapping[str, MorphedControlSurfaceMode] | None = None,
) -> MorphedMissionVLMInstallation:
    """Install morphed VLM lattices into every native RCAIDE Mission segment.

    Aerodynamic surrogates are disabled because they were trained on the
    unmorphed carrier Vehicle. The native no-surrogate RCAIDE VLM evaluator is
    retained; only its VLM call receives the fixed-topology morphed distribution.
    Static neutral-point initialization is similarly redirected to the same
    morphed lifting surfaces. Native mass, propulsion, parasite drag and
    fuselage correction still use the carrier Vehicle.
    """
    alpha = float(morph_fraction)
    if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("morph_fraction must be finite and lie in [0, 1].")
    if not callable(vlm_solver_factory):
        raise TypeError("vlm_solver_factory must be callable.")
    modes = dict(control_surface_modes or {})
    if any(not isinstance(mode, MorphedControlSurfaceMode) for mode in modes.values()):
        raise TypeError("control_surface_modes values must be MorphedControlSurfaceMode objects.")
    if any(name != mode.name for name, mode in modes.items()):
        raise ValueError("control_surface_modes keys must match each mode's name.")
    segments = getattr(mission, "segments", None)
    if segments is None or not callable(getattr(segments, "items", None)):
        raise TypeError("mission must expose an RCAIDE-like segments mapping.")
    aero_counter, stability_counter = [0], [0]
    control_command_history: list[Mapping[str, float]] = []
    seen_aero: dict[int, tuple[int, Any]] = {}
    seen_stability: set[int] = set()
    aero_count = 0
    stability_count = 0
    ids = tuple(transition.source.patch_ids if patch_order is None else patch_order)
    patch_weights = None

    for segment_tag, segment in segments.items():
        analyses = getattr(segment, "analyses", None)
        aero = getattr(analyses, "aerodynamics", None)
        if aero is None:
            raise ValueError(f"Mission segment {segment_tag!r} has no native aerodynamics analysis.")
        n_cases = int(segment.state.numerics.number_of_control_points)
        if n_cases < 1:
            raise ValueError(f"Mission segment {segment_tag!r} has invalid control-point count.")
        if id(aero) not in seen_aero:
            distribution = build_morphed_vlm_distribution(
                transition, alpha, n_cases=n_cases, patch_order=ids
            )
            aero.settings.use_surrogate = False
            if bool(getattr(aero.settings, "use_VORLAX_matrix_calculation", False)):
                raise NotImplementedError(
                    "Morphed activation-aware Mission currently requires the native body-frame VLM matrix."
                )
            original_initialize = aero.initialize

            def initialize_aero(
                vehicle: Any,
                _aero: Any = aero,
                _original: Any = original_initialize,
                _distribution: Any = distribution,
            ) -> None:
                _aero.settings.use_surrogate = False
                _original(vehicle)
                compute = _aero.process.compute.lift.inviscid_wings
                _aero.process.compute.lift.inviscid_wings = make_morphed_vlm_compute(
                    compute, transition.source, _distribution,
                    vlm_solver_factory=vlm_solver_factory,
                    call_counter=aero_counter,
                    transition=transition,
                    morph_fraction=alpha,
                    control_surface_modes=modes,
                    command_history=control_command_history,
                )
                _aero.vortex_distribution = _distribution

            aero.initialize = initialize_aero
            seen_aero[id(aero)] = (n_cases, distribution)
            aero_count += 1
            patch_weights = distribution["patch_activation_weights"]
        elif seen_aero[id(aero)][0] != n_cases:
            raise ValueError(
                "Segments sharing one RCAIDE aerodynamics analysis must use the same control-point count."
            )

        if patch_stability:
            stability = getattr(analyses, "stability", None)
            if stability is None:
                raise ValueError(f"Mission segment {segment_tag!r} has no native stability analysis.")
            if id(stability) not in seen_stability:
                settings = stability.settings
                include_roles = None
                if bool(getattr(settings, "fuselage_correction", True)) or not bool(
                    getattr(settings, "model_fuselage", True)
                ):
                    include_roles = (
                        "wing", "blended_wing_body", "horizontal_tail",
                        "vertical_tail", "vertical_wing", "centerbody",
                    )
                stability_distribution = build_morphed_vlm_distribution(
                    transition, alpha, n_cases=2, patch_order=ids,
                    include_roles=include_roles,
                )
                if bool(getattr(settings, "use_VORLAX_matrix_calculation", False)):
                    raise NotImplementedError(
                        "Morphed stability currently requires the native body-frame VLM matrix."
                    )
                stability.initialize = _make_morphed_neutral_point_initializer(
                    stability, transition.source, stability_distribution,
                    vlm_solver_factory=vlm_solver_factory,
                    call_counter=stability_counter,
                )
                seen_stability.add(id(stability))
                stability_count += 1

    if aero_count == 0:
        raise ValueError("No native RCAIDE aerodynamics analyses were installed.")
    return MorphedMissionVLMInstallation(
        morph_fraction=alpha,
        patch_order=ids,
        patch_activation_weights=patch_weights or {},
        aerodynamic_analysis_count=aero_count,
        stability_analysis_count=stability_count,
        _aerodynamic_calls=aero_counter,
        _stability_calls=stability_counter,
        _control_command_history=control_command_history,
    )


__all__ = [
    "MorphedMissionVLMInstallation",
    "MorphedControlSurfaceMode",
    "build_morphed_vlm_distribution",
    "build_morphed_vlm_geometry_proxy",
    "make_morphed_vlm_compute",
    "install_morphed_vlm_on_mission",
]
