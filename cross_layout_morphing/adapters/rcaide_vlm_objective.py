"""JAX-compatible bridge from sectioned lattice fields to RCAIDE's native VLM."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ..geometry.aircraft import AircraftGeometry


ResultScalarizer = Callable[[Any, Any], Any]
ReferenceGeometryProvider = Callable[[Any, Any, Any], tuple[Any, Any, Any]]
ConditionsProvider = Callable[[Any, Any, Any], Any]
CenterOfGravityProvider = Callable[[Any, Any], Any]



def make_trim_objective_scalarizer(
    *,
    target_lift_coefficient: float,
    target_pitching_moment_coefficient: float = 0.0,
    lift_weight: float = 1.0,
    pitching_moment_weight: float = 1.0,
    induced_drag_weight: float = 0.0,
    control_effort_weight: float = 0.0,
    control_design_indices: Sequence[int] = (),
) -> ResultScalarizer:
    """Build a differentiable lift/pitch trim merit function for native VLM.

    Pitching moment is evaluated about the interpolated CG used by the native
    objective. This is a soft-constraint merit function, not an exact trim
    solve: inspect CL/CM residuals separately and supply suitable flight
    conditions and control design variables.
    """
    values = {
        "target_lift_coefficient": target_lift_coefficient,
        "target_pitching_moment_coefficient": target_pitching_moment_coefficient,
        "lift_weight": lift_weight,
        "pitching_moment_weight": pitching_moment_weight,
        "induced_drag_weight": induced_drag_weight,
        "control_effort_weight": control_effort_weight,
    }
    for name, value in values.items():
        if not np.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    for name in ("lift_weight", "pitching_moment_weight",
                 "induced_drag_weight", "control_effort_weight"):
        if float(values[name]) < 0.0:
            raise ValueError(f"{name} must be non-negative.")
    indices = tuple(control_design_indices)
    if (any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0
            for i in indices) or len(set(indices)) != len(indices)):
        raise ValueError("control_design_indices must be unique non-negative integers.")

    def scalarizer(results: Any, design: Any) -> Any:
        xp = np
        if type(results.CLift).__module__.startswith(("jax", "jaxlib")):
            import jax.numpy as xp
        cl_error = xp.asarray(results.CLift)[0, 0] - float(target_lift_coefficient)
        cm_error = xp.asarray(results.CM)[0, 0] - float(target_pitching_moment_coefficient)
        cdi = xp.asarray(results.CDrag_induced)[0, 0]
        effort = xp.sum(xp.take(xp.asarray(design), xp.asarray(indices, dtype=int)) ** 2) if indices else xp.asarray(0.0)
        return (
            float(lift_weight) * cl_error**2
            + float(pitching_moment_weight) * cm_error**2
            + float(induced_drag_weight) * cdi
            + float(control_effort_weight) * effort
        )

    return scalarizer


class NativeRCAIDEVLMObjective:
    """Call the pinned RCAIDE VLM solver and reduce its results to one scalar.

    Coordinates, reference quantities and center of gravity remain in the
    active array namespace, allowing gradients through the native subsonic VLM
    solve. When an AircraftGeometry is supplied, mirrored patch sides are
    grouped into their physical RCAIDE wing component and fuselage lifting
    patches are excluded from geometry.wings, matching native postprocessing.

    A reference_geometry_provider should be supplied for whole-aircraft cases
    whose reference area/span differ from the sum/extent of the lattice (for
    example when the VLM lattice includes tails or fuselage lifting planes).
    The native solver's supersonic path is NumPy-only. Rotor-wake coupling,
    trim, viscous/profile drag and mission coupling are not added here.
    """

    def __init__(
        self,
        *,
        Data: Any,
        vlm_solver: Callable[..., Any],
        array_namespace: Callable[..., Any],
        patch_ids: Sequence[str],
        center_of_gravity_a: Any,
        center_of_gravity_b: Any,
        conditions: Any,
        settings: Any,
        scalarizer: ResultScalarizer,
        aircraft_geometry: AircraftGeometry | None = None,
        reference_geometry_provider: ReferenceGeometryProvider | None = None,
        conditions_provider: ConditionsProvider | None = None,
        center_of_gravity_provider: CenterOfGravityProvider | None = None,
    ) -> None:
        if not callable(Data) or not callable(vlm_solver):
            raise TypeError("Data and vlm_solver must be callable.")
        if not callable(array_namespace) or not callable(scalarizer):
            raise TypeError("array_namespace and scalarizer must be callable.")
        ids = tuple(patch_ids)
        if not ids or any(not isinstance(value, str) or not value for value in ids):
            raise ValueError("patch_ids must be a non-empty sequence of strings.")
        if len(set(ids)) != len(ids):
            raise ValueError("patch_ids must be unique.")
        if aircraft_geometry is not None:
            if not isinstance(aircraft_geometry, AircraftGeometry):
                raise TypeError("aircraft_geometry must be an AircraftGeometry or None.")
            if set(ids) != set(aircraft_geometry.patch_ids):
                raise ValueError(
                    "patch_ids must contain exactly the patches in aircraft_geometry."
                )
        if (
            reference_geometry_provider is not None
            and not callable(reference_geometry_provider)
        ):
            raise TypeError(
                "reference_geometry_provider must be callable or None."
            )
        if conditions_provider is not None and not callable(conditions_provider):
            raise TypeError("conditions_provider must be callable or None.")
        if center_of_gravity_provider is not None and not callable(center_of_gravity_provider):
            raise TypeError("center_of_gravity_provider must be callable or None.")

        cg_a = np.asarray(center_of_gravity_a, dtype=float)
        cg_b = np.asarray(center_of_gravity_b, dtype=float)
        if cg_a.shape != (3,) or cg_b.shape != (3,):
            raise ValueError("Both center-of-gravity inputs must have shape (3,).")
        if not np.all(np.isfinite(cg_a)) or not np.all(np.isfinite(cg_b)):
            raise ValueError("Center-of-gravity inputs must be finite.")

        self.Data = Data
        self.vlm_solver = vlm_solver
        self.array_namespace = array_namespace
        self.patch_ids = ids
        self.center_of_gravity_a = cg_a
        self.center_of_gravity_b = cg_b
        self.conditions = conditions
        self.settings = settings
        self.scalarizer = scalarizer
        self.aircraft_geometry = aircraft_geometry
        self.reference_geometry_provider = reference_geometry_provider
        self.conditions_provider = conditions_provider
        self.center_of_gravity_provider = center_of_gravity_provider

    def _reference_geometry(self, distribution: Any, design: Any, xp: Any):
        if self.reference_geometry_provider is None:
            reference_area = xp.sum(distribution.wing_areas[0])
            reference_span = (
                xp.max(distribution.Y[0]) - xp.min(distribution.Y[0])
            )
            reference_chord = reference_area / reference_span
        else:
            values = self.reference_geometry_provider(
                design, xp, distribution
            )
            if not isinstance(values, (tuple, list)) or len(values) != 3:
                raise ValueError(
                    "reference_geometry_provider must return (area, span, chord)."
                )
            reference_area, reference_span, reference_chord = (
                xp.asarray(value) for value in values
            )
            if any(
                value.shape != ()
                for value in (
                    reference_area,
                    reference_span,
                    reference_chord,
                )
            ):
                raise ValueError(
                    "Reference area, span and chord must each be scalar."
                )
        return reference_area, reference_span, reference_chord

    def _wing_components(self, distribution: Any, xp: Any):
        """Build physical wing metadata in the exact VLM surface order."""
        geometry_wings = self.Data()
        if self.aircraft_geometry is None:
            for index, patch_id in enumerate(self.patch_ids):
                wing = self.Data()
                wing.tag = patch_id
                wing.xz_plane_symmetric = False
                wing.areas = self.Data()
                wing.areas.reference = distribution.wing_areas[0, index]
                geometry_wings[patch_id] = wing
            return geometry_wings

        groups: dict[str, dict[str, Any]] = {}
        for index, patch_id in enumerate(self.patch_ids):
            patch = self.aircraft_geometry.patches[patch_id]
            if patch.role == "fuselage_vlm_surface":
                continue
            component_id = patch.component_id or patch_id
            metadata = (
                bool(patch.symmetric),
                patch.role in ("vertical_tail", "vertical_wing"),
            )
            group = groups.setdefault(
                component_id,
                {
                    "indices": [],
                    "sides": set(),
                    "metadata": metadata,
                    "role": patch.role,
                },
            )
            if group["metadata"] != metadata or group["role"] != patch.role:
                raise ValueError(
                    f"Component {component_id!r} has inconsistent VLM metadata."
                )
            group["indices"].append(index)
            if patch.side is not None:
                group["sides"].add(patch.side)

        for component_id, group in groups.items():
            symmetric, vertical = group["metadata"]
            if symmetric and group["sides"] != {"positive", "negative"}:
                raise ValueError(
                    f"Symmetric component {component_id!r} must contain both "
                    "positive and negative patch sides."
                )
            if not symmetric and len(group["indices"]) != 1:
                raise ValueError(
                    f"Non-symmetric component {component_id!r} must map to one "
                    "VLM surface patch."
                )
            wing = self.Data()
            wing.tag = (
                component_id.split(":", 1)[1]
                if component_id.startswith("wing:")
                else component_id
            )
            wing.xz_plane_symmetric = symmetric
            wing.vertical = vertical
            wing.areas = self.Data()
            wing.areas.reference = xp.sum(
                xp.stack([
                    distribution.wing_areas[0, index]
                    for index in group["indices"]
                ])
            )
            geometry_wings[component_id] = wing
        return geometry_wings

    def evaluate(self, distribution: Any, design: Any) -> Any:
        """Return the complete native RCAIDE VLM result object."""
        if int(distribution.n_w) != len(self.patch_ids):
            raise ValueError(
                "The VLM distribution surface count does not match patch_ids."
            )
        xp = self.array_namespace(
            distribution.XC, distribution.wing_areas, design
        )
        alpha = xp.asarray(design)[0]
        reference_area, reference_span, reference_chord = (
            self._reference_geometry(distribution, design, xp)
        )
        if self.center_of_gravity_provider is None:
            center_of_gravity = (
                (1.0 - alpha) * xp.asarray(self.center_of_gravity_a)
                + alpha * xp.asarray(self.center_of_gravity_b)
            )
        else:
            center_of_gravity = xp.asarray(
                self.center_of_gravity_provider(design, xp)
            )
            if center_of_gravity.shape != (3,):
                raise ValueError(
                    "center_of_gravity_provider must return one (x, y, z) vector."
                )
            if xp is np and not np.all(np.isfinite(center_of_gravity)):
                raise ValueError("center_of_gravity_provider must return finite coordinates.")

        geometry = self.Data()
        geometry.reference_area = reference_area
        geometry.reference_span = reference_span
        geometry.reference_chord = reference_chord
        geometry.mass_properties = self.Data()
        geometry.mass_properties.center_of_gravity = xp.reshape(
            center_of_gravity, (1, 3)
        )
        geometry.wings = self._wing_components(distribution, xp)
        geometry.fuselages = self.Data()
        geometry.networks = []

        conditions = (
            self.conditions
            if self.conditions_provider is None
            else self.conditions_provider(design, xp, self.conditions)
        )
        if conditions is None:
            raise ValueError("conditions_provider must return an RCAIDE conditions object.")
        return self.vlm_solver(
            conditions,
            self.settings,
            geometry,
            VD=distribution,
        )

    def __call__(self, distribution: Any, design: Any) -> Any:
        """Return the caller-selected scalar from the native VLM result."""
        xp = self.array_namespace(
            distribution.XC, distribution.wing_areas, design
        )
        value = xp.asarray(
            self.scalarizer(self.evaluate(distribution, design), design)
        )
        if value.shape != ():
            raise ValueError("The native VLM scalarizer must return one scalar.")
        return value


def make_native_rcaide_vlm_objective(
    *,
    patch_ids: Sequence[str],
    center_of_gravity_a: Any,
    center_of_gravity_b: Any,
    conditions: Any,
    settings: Any,
    scalarizer: ResultScalarizer,
    aircraft_geometry: AircraftGeometry | None = None,
    reference_geometry_provider: ReferenceGeometryProvider | None = None,
    Data: Any | None = None,
    vlm_solver: Callable[..., Any] | None = None,
    array_namespace: Callable[..., Any] | None = None,
    conditions_provider: ConditionsProvider | None = None,
    center_of_gravity_provider: CenterOfGravityProvider | None = None,
) -> NativeRCAIDEVLMObjective:
    """Create the native VLM objective after RCAIDE has been added to sys.path.

    Optional injections make the bridge testable and allow projects to select
    an explicitly pinned solver implementation. If omitted, imports are
    resolved from the active RCAIDE installation.
    """
    if Data is None or vlm_solver is None or array_namespace is None:
        try:
            from RCAIDE.Framework.Core import Data as RCAIDEData
            from RCAIDE.Framework.Core import array_namespace as rcaide_array_namespace
            from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM import (
                VLM as rcaide_vlm,
            )
        except ImportError as error:
            raise ImportError(
                "RCAIDE must be importable before creating the native VLM objective."
            ) from error
        Data = RCAIDEData if Data is None else Data
        vlm_solver = rcaide_vlm if vlm_solver is None else vlm_solver
        array_namespace = (
            rcaide_array_namespace if array_namespace is None else array_namespace
        )

    return NativeRCAIDEVLMObjective(
        Data=Data,
        vlm_solver=vlm_solver,
        array_namespace=array_namespace,
        patch_ids=patch_ids,
        center_of_gravity_a=center_of_gravity_a,
        center_of_gravity_b=center_of_gravity_b,
        conditions=conditions,
        settings=settings,
        scalarizer=scalarizer,
        aircraft_geometry=aircraft_geometry,
        reference_geometry_provider=reference_geometry_provider,
        conditions_provider=conditions_provider,
        center_of_gravity_provider=center_of_gravity_provider,
    )



def make_alpha_conditions_provider(
    Data: Any,
    baseline_conditions: Any,
    *,
    design_index: int = -1,
) -> ConditionsProvider:
    """Build fresh RCAIDE VLM conditions with alpha read from a design vector.

    Only angle of attack is design-dependent. Beta, Mach, velocity and body
    rates are copied as static NumPy arrays. Keeping those fields host-side
    matches the pinned VLM's static-case setup while the private activation-
    aware solver dispatches the alpha sine/cosine kernels through JAX.
    """
    if not callable(Data):
        raise TypeError("Data must be a callable RCAIDE Data constructor.")
    if isinstance(design_index, bool) or int(design_index) != design_index:
        raise ValueError("design_index must be an integer.")
    try:
        baseline_conditions.aerodynamics.angles.beta
        baseline_conditions.freestream.mach_number
        baseline_conditions.freestream.velocity
        baseline_conditions.static_stability.pitch_rate
        baseline_conditions.static_stability.roll_rate
        baseline_conditions.static_stability.yaw_rate
    except AttributeError as error:
        raise ValueError(
            "baseline_conditions must contain VLM angles, freestream and body-rate fields."
        ) from error

    def provider(design: Any, xp: Any, base: Any) -> Any:
        vector = xp.asarray(design)
        index = int(design_index)
        if index < -vector.shape[0] or index >= vector.shape[0]:
            raise ValueError("design_index is outside the supplied design vector.")
        conditions = Data()
        conditions.aerodynamics = Data()
        conditions.aerodynamics.angles = Data()
        conditions.aerodynamics.angles.alpha = xp.reshape(vector[index], (1, 1))
        conditions.aerodynamics.angles.beta = np.array(
            base.aerodynamics.angles.beta, dtype=float, copy=True
        )
        conditions.freestream = Data()
        conditions.freestream.mach_number = np.array(
            base.freestream.mach_number, dtype=float, copy=True
        )
        conditions.freestream.velocity = np.array(
            base.freestream.velocity, dtype=float, copy=True
        )
        conditions.static_stability = Data()
        for name in ("pitch_rate", "roll_rate", "yaw_rate"):
            setattr(
                conditions.static_stability,
                name,
                np.array(
                    getattr(base.static_stability, name),
                    dtype=float,
                    copy=True,
                ),
            )
        return conditions

    return provider
