"""Activation-aware circulation solves for fixed-inventory VLM lattices.

For panel participation a_i in [0, 1], the native VLM system A Gamma = b
becomes [diag(a) A + diag((1-a) diag(A))] Gamma = diag(a) b. Active rows
retain native no-penetration; inactive rows impose Gamma_i=0; partial rows
blend tangency with a self-influence regularizer. Geometry is never scaled.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import wraps
import inspect
import textwrap
from types import FunctionType
from typing import Any

import numpy as np

from .rcaide_vlm_objective import NativeRCAIDEVLMObjective
from .sectioned_vlm import VLMDistribution


def _namespace(value: Any, xp: Any | None):
    if xp is not None:
        return xp
    module = type(value).__module__
    if module.startswith("jax") or module.startswith("jaxlib"):
        import jax.numpy as jnp
        return jnp
    return np


def _validate_numpy_activation(activation: Any, n_panels: int) -> np.ndarray:
    values = np.asarray(activation, dtype=float)
    if values.shape != (n_panels,):
        raise ValueError(f"panel_activation must have shape ({n_panels},); got {values.shape}.")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("panel_activation values must be finite and lie in [0, 1].")
    return values


def activate_vlm_influence_matrix(influence_matrix: Any, panel_activation: Any, *, xp: Any | None = None) -> Any:
    """Apply activation rows and diagonal self-influence regularization."""
    namespace = _namespace(influence_matrix, xp)
    matrix = namespace.asarray(influence_matrix)
    if matrix.ndim not in (2, 3) or matrix.shape[-2] != matrix.shape[-1]:
        raise ValueError("influence_matrix must have shape (n,n) or (n_case,n,n).")
    n_panels = matrix.shape[-1]
    activation = namespace.asarray(panel_activation, dtype=matrix.dtype)
    if activation.shape != (n_panels,):
        raise ValueError(f"panel_activation must have shape ({n_panels},); got {activation.shape}.")
    if namespace is np:
        activation = _validate_numpy_activation(activation, n_panels)

    diagonal = namespace.diagonal(matrix, axis1=-2, axis2=-1)
    if namespace is np:
        if not np.all(np.isfinite(matrix)):
            raise ValueError("influence_matrix must contain only finite values.")
        inactive = activation < 1.0
        if np.any(np.abs(diagonal[..., inactive]) <= np.finfo(matrix.dtype).tiny):
            raise ValueError("Inactive/partial panels require nonzero diagonal self-influence.")

    identity = namespace.eye(n_panels, dtype=matrix.dtype)
    if matrix.ndim == 2:
        return activation[:, None] * matrix + identity * ((1.0 - activation) * diagonal)[None, :]
    regularizer = (1.0 - activation)[None, :] * diagonal
    return activation[None, :, None] * matrix + identity[None, :, :] * regularizer[:, None, :]


def activate_vlm_rhs(rhs: Any, panel_activation: Any, *, xp: Any | None = None) -> Any:
    """Scale each panel's normal-flow residual by its participation weight."""
    namespace = _namespace(rhs, xp)
    values = namespace.asarray(rhs)
    if values.ndim < 1:
        raise ValueError("rhs must have at least one dimension.")
    n_panels = int(np.shape(panel_activation)[-1])
    if values.shape[-1] == n_panels:
        panel_axis = values.ndim - 1
    elif values.ndim >= 2 and values.shape[-2] == n_panels:
        panel_axis = values.ndim - 2
    else:
        raise ValueError("rhs must contain the panel dimension on one of its last two axes.")
    activation = namespace.asarray(panel_activation, dtype=values.dtype)
    if activation.shape != (n_panels,):
        raise ValueError(f"panel_activation must have shape ({n_panels},).")
    if namespace is np:
        _validate_numpy_activation(activation, n_panels)
    shape = [1] * values.ndim
    shape[panel_axis] = n_panels
    return values * namespace.reshape(activation, tuple(shape))


def activate_vlm_linear_system(influence_matrix: Any, rhs: Any, panel_activation: Any, *, xp: Any | None = None) -> tuple[Any, Any]:
    """Return the activation-aware matrix and RHS for physical circulation."""
    namespace = _namespace(influence_matrix, xp)
    return (
        activate_vlm_influence_matrix(influence_matrix, panel_activation, xp=namespace),
        activate_vlm_rhs(rhs, panel_activation, xp=namespace),
    )


def panel_activation_from_patch_weights(distribution: Any, patch_ids: Sequence[str], patch_weights: Mapping[str, Any], *, xp: Any | None = None) -> Any:
    """Expand one scalar activation per ordered patch into panel-wise weights."""
    ids = tuple(patch_ids)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("patch_ids must be a non-empty sequence of unique IDs.")
    if not isinstance(patch_weights, Mapping) or set(patch_weights) != set(ids):
        raise ValueError("patch_weights must contain exactly the patch IDs in patch order.")
    if int(distribution.n_w) != len(ids):
        raise ValueError("patch_ids must match the VLM distribution surface count.")
    declared_order = distribution.get("patch_ids")
    if declared_order is not None and tuple(declared_order) != ids:
        raise ValueError(
            "patch_ids must match the VLM distribution's declared patch order."
        )
    namespace = _namespace(distribution.XC, xp)
    n_sw = np.asarray(distribution.n_sw)[0]
    n_cw = np.asarray(distribution.n_cw)[0]
    if n_sw.shape != (len(ids),) or n_cw.shape != (len(ids),):
        raise ValueError("VLM n_sw/n_cw metadata must contain one entry per patch.")

    pieces = []
    for index, patch_id in enumerate(ids):
        count = int(n_sw[index]) * int(n_cw[index])
        if count < 1:
            raise ValueError(f"Patch {patch_id!r} has no VLM panels.")
        weight = namespace.asarray(patch_weights[patch_id])
        if weight.shape != ():
            raise ValueError(f"Activation for patch {patch_id!r} must be scalar.")
        if namespace is np:
            _validate_numpy_activation(np.full(count, float(weight)), count)
        pieces.append(namespace.ones((count,), dtype=distribution.XC.dtype) * weight)

    output = namespace.concatenate(pieces, axis=0)
    if output.shape != (int(distribution.n_cp),):
        raise ValueError("Patch panel counts do not sum to distribution.n_cp.")
    return output



def strip_activation_from_panel_weights(
    distribution: Any, panel_activation: Any, *, xp: Any | None = None
) -> Any:
    """Reduce uniform chordwise panel weights to one value per span strip.

    RCAIDE's leading-edge suction correction is strip-based rather than
    panel-based. The first (leading-edge) panel weight is used for each strip;
    NumPy inputs are checked to ensure all chordwise panels in that strip
    share one lifecycle weight, as they do for patch-level topology weights.
    """
    namespace = _namespace(panel_activation, xp)
    weights = namespace.asarray(panel_activation)
    n_sw = np.asarray(distribution.n_sw)[0]
    n_cw = np.asarray(distribution.n_cw)[0]
    if n_sw.shape != n_cw.shape or n_sw.ndim != 1:
        raise ValueError("VLM n_sw/n_cw metadata must be matching one-dimensional arrays.")
    n_panels = int(np.sum(n_sw * n_cw))
    if weights.shape != (n_panels,):
        raise ValueError(f"panel_activation must have shape ({n_panels},).")
    if namespace is np:
        _validate_numpy_activation(weights, n_panels)

    strips = []
    offset = 0
    for span_count, chord_count in zip(n_sw, n_cw):
        span_count, chord_count = int(span_count), int(chord_count)
        block = namespace.reshape(
            weights[offset:offset + span_count * chord_count],
            (span_count, chord_count),
        )
        if namespace is np and not np.allclose(
            block, block[:, :1], rtol=0.0, atol=1.0e-12
        ):
            raise ValueError(
                "Leading-edge suction activation requires a uniform weight "
                "across each chordwise strip."
            )
        strips.append(block[:, 0])
        offset += span_count * chord_count
    result = namespace.concatenate(strips, axis=0)
    if result.shape != (int(np.sum(n_sw)),):
        raise ValueError("Strip activation count does not match VLM strip metadata.")
    return result



class _NumpyArrayDispatch:
    """Keep static NumPy helpers while dispatching traced VLM kernels to JAX."""

    _DYNAMIC = {"abs", "sin", "cos", "sqrt", "sign", "where", "ones_like"}

    def __init__(self, array_namespace):
        self._array_namespace = array_namespace

    def __getattr__(self, name: str):
        if name in self._DYNAMIC:
            return getattr(self._array_namespace, name)
        return getattr(np, name)


def _private_array_dispatch_function(function: FunctionType, array_namespace: Any) -> FunctionType:
    """Clone a solver helper with a private NumPy-to-array-namespace dispatch."""
    function_globals = dict(function.__globals__)
    original_numpy = function_globals.get("np", np)
    dispatch = _NumpyArrayDispatch(array_namespace)
    function_globals["np"] = dispatch
    original_namespace = function_globals.get("array_namespace")
    if callable(original_namespace):
        def dispatched_array_namespace(*values):
            detected = original_namespace(*values)
            return dispatch if detected is original_numpy else detected
        function_globals["array_namespace"] = dispatched_array_namespace

    nested_rhs = function_globals.get("build_RHS")
    if function.__name__ != "build_RHS" and isinstance(nested_rhs, FunctionType):
        function_globals["build_RHS"] = _private_array_dispatch_function(
            nested_rhs, array_namespace
        )

    isolated = FunctionType(
        function.__code__, function_globals,
        name=function.__name__,
        argdefs=function.__defaults__,
        closure=function.__closure__,
    )
    isolated.__kwdefaults__ = function.__kwdefaults__
    return isolated


def make_activation_aware_vlm_solver(native_vlm_solver: Callable[..., Any]):
    """Wrap RCAIDE VLM using a private function-global namespace, not monkey-patching."""
    if not callable(native_vlm_solver) or not isinstance(native_vlm_solver, FunctionType):
        raise TypeError("native_vlm_solver must be a Python function, such as RCAIDE VLM.")

    case_dependent_code = None

    @wraps(native_vlm_solver)
    def activation_aware_vlm(conditions, settings, geometry, VD=None):
        if VD is None:
            return native_vlm_solver(conditions, settings, geometry, VD=VD)
        activation = VD.get("panel_activation") if isinstance(VD, Mapping) else getattr(VD, "panel_activation", None)
        if activation is None:
            return native_vlm_solver(conditions, settings, geometry, VD=VD)
        if bool(getattr(settings, "use_VORLAX_matrix_calculation", False)):
            raise NotImplementedError(
                "Activation-aware VLM currently supports RCAIDE's body-frame "
                "influence matrix, not use_VORLAX_matrix_calculation=True."
            )

        if not isinstance(VD, Mapping):
            raise TypeError("Activation-aware VLM requires a mapping-like distribution.")
        active_distribution = VLMDistribution(VD)
        strip_activation = strip_activation_from_panel_weights(active_distribution, activation)
        flag = active_distribution.get("exposed_leading_edge_flag")
        if flag is not None:
            namespace = _namespace(activation, None)
            flag_values = namespace.asarray(flag)
            if flag_values.ndim == 1:
                scale = strip_activation
            elif flag_values.ndim == 2:
                scale = strip_activation[None, :]
            else:
                raise ValueError("exposed_leading_edge_flag must be one- or two-dimensional.")
            if flag_values.shape[-1] != strip_activation.shape[0]:
                raise ValueError("Leading-edge flag count does not match panel strip activation.")
            active_distribution["exposed_leading_edge_flag"] = flag_values * scale

        namespace_globals = dict(native_vlm_solver.__globals__)
        original_numpy = namespace_globals.get("np", np)
        activation_namespace = _namespace(activation, None)
        numpy_dispatch = _NumpyArrayDispatch(activation_namespace)
        namespace_globals["np"] = numpy_dispatch
        original_array_namespace = namespace_globals.get("array_namespace")
        if original_array_namespace is not None:
            def dispatched_array_namespace(*values):
                detected = original_array_namespace(*values)
                return numpy_dispatch if detected is original_numpy else detected
            namespace_globals["array_namespace"] = dispatched_array_namespace
        original_induced_velocity = namespace_globals["compute_wing_induced_velocity"]
        original_rhs_builder = namespace_globals["compute_RHS_matrix"]
        isolated_rhs_builder = _private_array_dispatch_function(
            original_rhs_builder, activation_namespace
        )

        def weighted_induced_velocity(*args, **kwargs):
            matrix, semispan, rflag, ew = original_induced_velocity(*args, **kwargs)
            delta = kwargs.get("delta", args[3] if len(args) > 3 else None)
            if delta is not None:
                matrix = activate_vlm_influence_matrix(matrix, activation)
            else:
                ew = activate_vlm_influence_matrix(ew, activation)
            return matrix, semispan, rflag, ew

        def weighted_rhs_builder(*args, **kwargs):
            result = isolated_rhs_builder(*args, **kwargs)
            result.RHS = activate_vlm_rhs(result.RHS, activation)
            return result

        namespace_globals["compute_wing_induced_velocity"] = weighted_induced_velocity
        namespace_globals["compute_RHS_matrix"] = weighted_rhs_builder
        nonlocal case_dependent_code
        solver_code = native_vlm_solver.__code__
        if VD.get("case_dependent_geometry", False):
            # Pinned RCAIDE shares the influence matrix for identical Mach.
            # Different control-point geometry invalidates that optimization.
            # Compile only a private copy; fail closed if upstream changes.
            if case_dependent_code is None:
                source = textwrap.dedent(inspect.getsource(native_vlm_solver))
                anchor = "if one_mach:"
                if source.count(anchor) != 2:
                    raise RuntimeError("Pinned RCAIDE VLM matrix-sharing contract changed.")
                source = source.replace(
                    "    if one_mach:", "    one_mach = False\n    if one_mach:", 1
                )
                local = {}
                exec(compile(source, inspect.getfile(native_vlm_solver), "exec"),
                     dict(native_vlm_solver.__globals__), local)
                case_dependent_code = local[native_vlm_solver.__name__].__code__
            solver_code = case_dependent_code
        isolated_solver = FunctionType(
            solver_code, namespace_globals,
            name=native_vlm_solver.__name__,
            argdefs=native_vlm_solver.__defaults__,
            closure=native_vlm_solver.__closure__,
        )
        isolated_solver.__kwdefaults__ = native_vlm_solver.__kwdefaults__
        return isolated_solver(conditions, settings, geometry, VD=active_distribution)

    return activation_aware_vlm


class ActivationAwareNativeRCAIDEVLMObjective(NativeRCAIDEVLMObjective):
    """Native RCAIDE VLM objective with per-design patch lifecycle weights."""

    def __init__(self, *, patch_activation_provider: Callable[[Any, Any], Mapping[str, Any]], **kwargs):
        if not callable(patch_activation_provider):
            raise TypeError("patch_activation_provider must be callable.")
        native_solver = kwargs.get("vlm_solver")
        if native_solver is None:
            try:
                from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM import VLM
            except ImportError as error:
                raise ImportError("RCAIDE must be importable before creating the activation-aware objective.") from error
            native_solver = VLM
        kwargs["vlm_solver"] = make_activation_aware_vlm_solver(native_solver)
        super().__init__(**kwargs)
        self.patch_activation_provider = patch_activation_provider

    def evaluate(self, distribution: Any, design: Any) -> Any:
        xp = self.array_namespace(distribution.XC, distribution.wing_areas, design)
        patch_weights = self.patch_activation_provider(design, xp)
        panel_weights = panel_activation_from_patch_weights(
            distribution, self.patch_ids, patch_weights, xp=xp
        )
        activated_distribution = VLMDistribution(distribution)
        activated_distribution["panel_activation"] = panel_weights
        return super().evaluate(activated_distribution, design)


def make_activation_aware_native_rcaide_vlm_objective(
    *,
    patch_activation_provider: Callable[[Any, Any], Mapping[str, Any]],
    patch_ids: Sequence[str],
    center_of_gravity_a: Any,
    center_of_gravity_b: Any,
    conditions: Any,
    settings: Any,
    scalarizer: Callable[[Any, Any], Any],
    aircraft_geometry: Any = None,
    reference_geometry_provider: Callable[[Any, Any, Any], tuple[Any, Any, Any]] | None = None,
    Data: Any | None = None,
    vlm_solver: Callable[..., Any] | None = None,
    array_namespace: Callable[..., Any] | None = None,
    conditions_provider: Callable[[Any, Any, Any], Any] | None = None,
    center_of_gravity_provider: Callable[[Any, Any], Any] | None = None,
) -> ActivationAwareNativeRCAIDEVLMObjective:
    """Create the activation-aware objective using the active RCAIDE installation."""
    if Data is None or vlm_solver is None or array_namespace is None:
        try:
            from RCAIDE.Framework.Core import Data as RCAIDEData
            from RCAIDE.Framework.Core import array_namespace as rcaide_array_namespace
            from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM import VLM
        except ImportError as error:
            raise ImportError("RCAIDE must be importable before creating the activation-aware native VLM objective.") from error
        Data = RCAIDEData if Data is None else Data
        vlm_solver = VLM if vlm_solver is None else vlm_solver
        array_namespace = rcaide_array_namespace if array_namespace is None else array_namespace

    return ActivationAwareNativeRCAIDEVLMObjective(
        Data=Data, vlm_solver=vlm_solver, array_namespace=array_namespace,
        patch_ids=patch_ids, center_of_gravity_a=center_of_gravity_a,
        center_of_gravity_b=center_of_gravity_b, conditions=conditions,
        settings=settings, scalarizer=scalarizer, aircraft_geometry=aircraft_geometry,
        reference_geometry_provider=reference_geometry_provider,
        conditions_provider=conditions_provider,
        center_of_gravity_provider=center_of_gravity_provider,
        patch_activation_provider=patch_activation_provider,
    )


__all__ = [
    "ActivationAwareNativeRCAIDEVLMObjective", "activate_vlm_influence_matrix",
    "activate_vlm_rhs", "activate_vlm_linear_system",
    "make_activation_aware_native_rcaide_vlm_objective",
    "make_activation_aware_vlm_solver", "panel_activation_from_patch_weights",
    "strip_activation_from_panel_weights",
]
