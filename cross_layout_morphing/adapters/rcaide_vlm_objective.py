"""JAX-compatible bridge from sectioned lattice fields to RCAIDE's native VLM."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np


ResultScalarizer = Callable[[Any, Any], Any]


class NativeRCAIDEVLMObjective:
    """Call the pinned RCAIDE VLM solver and reduce its results to one scalar.

    The wrapper constructs the minimal native geometry metadata required by
    RCAIDE from the differentiable VLM distribution. Coordinates, reference
    area/span/chord, and interpolated center of gravity remain in the active
    array namespace, so gradients can propagate through the native subsonic
    VLM solve when the supplied lattice fields are JAX arrays.

    The native solver's supersonic path is NumPy-only. This wrapper targets
    subsonic cases with explicit sectioned lifting surfaces and no rotor-wake
    coupling. It does not add omitted fuselage body-lift planes, tails,
    propulsion wakes, trim, or viscous/profile drag.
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

    def evaluate(self, distribution: Any, design: Any) -> Any:
        """Return the complete native RCAIDE VLM result object."""
        if int(distribution.n_w) != len(self.patch_ids):
            raise ValueError(
                "The VLM distribution surface count does not match patch_ids."
            )
        xp = self.array_namespace(distribution.XC, distribution.wing_areas, design)
        alpha = xp.asarray(design)[0]
        reference_area = xp.sum(distribution.wing_areas[0])
        reference_span = xp.max(distribution.Y[0]) - xp.min(distribution.Y[0])
        reference_chord = reference_area / reference_span
        center_of_gravity = (
            (1.0 - alpha) * xp.asarray(self.center_of_gravity_a)
            + alpha * xp.asarray(self.center_of_gravity_b)
        )

        geometry = self.Data()
        geometry.reference_area = reference_area
        geometry.reference_span = reference_span
        geometry.reference_chord = reference_chord
        geometry.mass_properties = self.Data()
        geometry.mass_properties.center_of_gravity = xp.reshape(
            center_of_gravity, (1, 3)
        )
        geometry.wings = self.Data()
        for index, patch_id in enumerate(self.patch_ids):
            wing = self.Data()
            wing.tag = patch_id
            wing.xz_plane_symmetric = False
            wing.areas = self.Data()
            wing.areas.reference = distribution.wing_areas[0, index]
            geometry.wings[patch_id] = wing
        geometry.networks = []

        return self.vlm_solver(
            self.conditions,
            self.settings,
            geometry,
            VD=distribution,
        )

    def __call__(self, distribution: Any, design: Any) -> Any:
        """Return the caller-selected scalar from the native VLM result."""
        xp = self.array_namespace(distribution.XC, distribution.wing_areas, design)
        value = xp.asarray(self.scalarizer(self.evaluate(distribution, design), design))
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
    Data: Any | None = None,
    vlm_solver: Callable[..., Any] | None = None,
    array_namespace: Callable[..., Any] | None = None,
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
    )
