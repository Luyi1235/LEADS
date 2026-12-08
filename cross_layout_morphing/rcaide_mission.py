"""RCAIDE VLM analysis hook for fixed-topology section morphing.

The hook delegates the complete non-surrogate analysis to RCAIDE's own
evaluate_no_surrogate routine. A ContextVar-backed VLM dispatcher injects the
section lattice into every VLM call made by that routine, including its
equilibrium and stability-derivative perturbation cases.
"""
from __future__ import annotations

from contextvars import ContextVar
from functools import partial
import importlib
from typing import Any, Mapping

from .section_lattice import section_reference_values


def _contains_jax_tracer(value: Any) -> bool:
    """Find JAX values in nested positional/keyword arguments without importing JAX."""
    if hasattr(value, "aval") or type(value).__module__.startswith(("jax", "jaxlib")):
        return True
    if isinstance(value, (tuple, list)):
        return any(_contains_jax_tracer(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_jax_tracer(item) for item in value.values())
    return False


class _UFuncDispatchProxy:
    """Dispatch NumPy ufunc calls and reductions to JAX when their inputs are traced."""

    def __init__(self, ufunc: Any):
        self._ufunc = ufunc
        self.__name__ = ufunc.__name__

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if _contains_jax_tracer(args) or _contains_jax_tracer(kwargs):
            import jax.numpy as jnp
            return getattr(jnp, self.__name__)(*args, **kwargs)
        return self._ufunc(*args, **kwargs)

    def __getattr__(self, method_name: str) -> Any:
        value = getattr(self._ufunc, method_name)
        if not callable(value):
            return value

        def dispatch(*args: Any, **kwargs: Any) -> Any:
            if _contains_jax_tracer(args) or _contains_jax_tracer(kwargs):
                import jax.numpy as jnp
                jax_ufunc = getattr(jnp, self.__name__)
                jax_method = getattr(jax_ufunc, method_name, None)
                if jax_method is not None:
                    return jax_method(*args, **kwargs)
                if self.__name__ == "add" and method_name == "reduceat":
                    array, indices = args[:2]
                    axis = kwargs.get("axis", 0)
                    # RCAIDE uses reduceat only with static VLM strip boundaries.
                    import numpy as np
                    starts = np.asarray(args[1], dtype=int).reshape(-1)
                    pieces = []
                    for i, start in enumerate(starts):
                        end = starts[i + 1] if i + 1 < len(starts) else array.shape[axis]
                        slices = [slice(None)] * array.ndim
                        if start >= end:
                            pieces.append(jnp.take(array, start, axis=axis))
                        else:
                            slices[axis] = slice(int(start), int(end))
                            pieces.append(jnp.sum(array[tuple(slices)], axis=axis))
                    return jnp.stack(pieces, axis=axis)
            return value(*args, **kwargs)

        return dispatch


class _NumpyDispatchProxy:
    """Keep RCAIDE's mixed NumPy/array-namespace VLM modules JAX-traceable.

    Only calls whose arguments contain JAX values are dispatched to jax.numpy;
    ordinary NumPy operations retain their original implementation.
    """

    def __init__(self, numpy_module: Any, *, tracer_all_is_false: bool = False):
        self._numpy = numpy_module
        self._tracer_all_is_false = tracer_all_is_false

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._numpy, name)
        if name == "linalg":
            return _NumpyDispatchProxy(value)
        ufunc_type = getattr(self._numpy, "ufunc", None)
        if ufunc_type is not None and isinstance(value, ufunc_type):
            return _UFuncDispatchProxy(value)
        if not callable(value):
            return value

        def dispatch(*args: Any, **kwargs: Any) -> Any:
            has_jax_values = _contains_jax_tracer(args) or _contains_jax_tracer(kwargs)
            if name == "all" and self._tracer_all_is_false and has_jax_values:
                # evaluate_no_surrogate only uses this boolean to zero CY when
                # all lateral states are identically zero. During a trace that
                # predicate is dynamic, so conservatively retain computed CY.
                return False
            if has_jax_values:
                try:
                    import jax.numpy as jnp
                    jax_function = getattr(jnp, name, None)
                except ImportError:  # pragma: no cover - optional dependency
                    jax_function = None
                if jax_function is not None:
                    return jax_function(*args, **kwargs)
            return value(*args, **kwargs)

        return dispatch


def _install_vlm_jax_rhs_compat() -> None:
    """Install scoped JAX-compatibility shims for RCAIDE's mixed-namespace VLM modules."""
    module_names = (
        "RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.compute_RHS_matrix",
        "RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM",
        "RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.evaluate_VLM",
    )
    for module_name in module_names:
        module = importlib.import_module(module_name)
        if getattr(module, "_section_morph_jax_compat_installed", False):
            continue
        # Minimal test stubs may omit NumPy; only real RCAIDE modules need this proxy.
        original_numpy = getattr(module, "np", None)
        if original_numpy is None:
            continue
        proxy_numpy = _NumpyDispatchProxy(
            original_numpy,
            tracer_all_is_false=module_name.endswith(".evaluate_VLM"),
        )
        module._section_morph_original_numpy = original_numpy
        module.np = proxy_numpy
        if module_name.endswith(".VLM"):
            original_array_namespace = module.array_namespace

            # Bind this module namespace as defaults so the loop cannot
            # leak a later module's NumPy proxy into this closure.
            def array_namespace_with_proxy(
                *values: Any,
                _original_array_namespace: Any = original_array_namespace,
                _original_numpy: Any = original_numpy,
                _proxy_numpy: Any = proxy_numpy,
                **kwargs: Any,
            ) -> Any:
                namespace = _original_array_namespace(*values, **kwargs)
                return _proxy_numpy if namespace is _original_numpy else namespace

            module.array_namespace = array_namespace_with_proxy
        module._section_morph_jax_compat_installed = True


_ACTIVE_SECTION_VLM: ContextVar[Any] = ContextVar("active_section_vlm", default=None)
_EVALUATE_MODULE = None
_ORIGINAL_VLM = None


def _dispatch_vlm(conditions: Any, settings: Any, geometry: Any, VD: Any = None) -> Any:
    """Dispatch a VLM call through the active section-layout context, if any."""
    if _ACTIVE_SECTION_VLM.get() is None:
        return _ORIGINAL_VLM(conditions, settings, geometry, VD=VD)

    from .section_lattice import inject_section_layouts_into_vortex_distribution

    base_vd, section_layouts = _ACTIVE_SECTION_VLM.get()
    source_vd = base_vd if VD is None else VD
    updated = inject_section_layouts_into_vortex_distribution(
        source_vd, geometry, section_layouts, settings
    )
    n_cases = len(conditions.aerodynamics.angles.alpha)
    if int(updated.XA1.shape[0]) != n_cases:
        from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution import (
            repeat_vortex_distribution,
        )
        updated = repeat_vortex_distribution(updated, n_cases)
    return _ORIGINAL_VLM(conditions, settings, geometry, VD=updated)


def _install_vlm_dispatcher() -> Any:
    """Install one context-aware dispatcher into RCAIDE's evaluate_VLM module."""
    global _EVALUATE_MODULE, _ORIGINAL_VLM
    module_name = (
        "RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.evaluate_VLM"
    )
    module = importlib.import_module(module_name)
    _install_vlm_jax_rhs_compat()
    if getattr(module, "_section_morph_dispatch_installed", False):
        _EVALUATE_MODULE = module
        _ORIGINAL_VLM = module._section_morph_original_vlm
        return module

    _EVALUATE_MODULE = module
    _ORIGINAL_VLM = module.VLM
    module._section_morph_original_vlm = _ORIGINAL_VLM
    module.VLM = _dispatch_vlm
    module._section_morph_dispatch_installed = True
    return module


def _evaluate_jax_mission_aerodynamics(
    module: Any, state: Any, settings: Any, vehicle: Any
) -> None:
    """Evaluate only mission-relevant VLM forces on JAX arrays.

    RCAIDE's full non-surrogate evaluator additionally finite-differences
    stability derivatives by mutating preallocated NumPy condition arrays.
    Mission force residuals consume the primary aerodynamic forces, not those
    derivatives. This trace-safe path therefore keeps the same main VLM solve
    and drag buildup while omitting the unused stability-derivative sweep.
    """
    conditions = state.conditions
    results = module.VLM(conditions, settings, vehicle)

    conditions.aerodynamics.coefficients.lift.inviscid.wings = results.CLift_wings
    conditions.aerodynamics.coefficients.lift.inviscid.total = results.CLift
    conditions.aerodynamics.coefficients.lift.spanwise = results.sectional_CLift
    conditions.aerodynamics.coefficients.drag.induced.wings = results.CDrag_induced_wings
    conditions.aerodynamics.coefficients.drag.induced.spanwise = results.sectional_CDrag_induced
    conditions.aerodynamics.coefficients.drag.induced.inviscid = results.CDrag_induced
    conditions.aerodynamics.coefficients.differential_surface_pressure = results.CP
    conditions.aerodynamics.angles.induced = results.alpha_induced
    conditions.aerodynamics.spanwise_stations = results.spanwise_stations
    conditions.aerodynamics.gamma = results.gamma

    # Same RCAIDE drag buildup used by evaluate_no_surrogate for the main state.
    module.apply_drag_corrections(state, settings, vehicle)

    stability = conditions.static_stability.coefficients
    stability.X = results.CX
    stability.Y = results.CY
    stability.Z = results.CZ
    stability.L = results.CL
    stability.M = results.CM
    stability.N = results.CN


def evaluate_section_morphed_vlm_analysis(
    state: Any,
    settings: Any,
    vehicle: Any,
    *,
    base_vd: Any,
    section_layouts: Mapping[str, Any],
    static_leading_edge_suction_multiplier: float | None = None,
) -> Any:
    """Run RCAIDE's non-surrogate VLM analysis with section injection.

    NumPy evaluations delegate to RCAIDE's complete evaluator, including its
    stability-derivative sweep. During JAX tracing, use the mission-force path:
    the same primary VLM solve and drag buildup, without finite-difference
    stability perturbations that mutate NumPy condition arrays. Mission force
    residuals do not consume those stability derivatives.
    """
    module = _install_vlm_dispatcher()
    token = _ACTIVE_SECTION_VLM.set((base_vd, section_layouts))
    original_suction_multiplier = getattr(
        settings, "leading_edge_suction_multiplier", None
    )
    pin_suction_multiplier = static_leading_edge_suction_multiplier is not None
    try:
        if pin_suction_multiplier:
            # RCAIDE's VLM applies a boolean-mask in-place update to SPC. Keep
            # this configuration scalar static during a JAX trace so SPC stays
            # a mutable host array; it is not a mission design variable.
            settings.leading_edge_suction_multiplier = (
                static_leading_edge_suction_multiplier
            )
        if _contains_jax_tracer((state, settings, vehicle)):
            return _evaluate_jax_mission_aerodynamics(
                module, state, settings, vehicle
            )
        return module.evaluate_no_surrogate(state, settings, vehicle)
    finally:
        if pin_suction_multiplier:
            settings.leading_edge_suction_multiplier = original_suction_multiplier
        _ACTIVE_SECTION_VLM.reset(token)


_SECTION_LAYOUT_FIELDS = (
    "span", "root_chord", "origin", "eta", "xi", "chord_ratio",
    "leading_edge_x", "leading_edge_z", "twist", "camber",
)


def _mutable_section_layouts(section_layouts: Mapping[str, Any]) -> Any:
    """Copy layouts into RCAIDE Data containers so compiled Mission inputs can trace them."""
    from RCAIDE.Framework.Core import Data

    dynamic_layouts = Data()
    for wing_tag, layout in section_layouts.items():
        dynamic_layout = Data()
        for field in _SECTION_LAYOUT_FIELDS:
            dynamic_layout[field] = (
                layout[field] if isinstance(layout, Mapping) else getattr(layout, field)
            )
        dynamic_layouts[wing_tag] = dynamic_layout
    return dynamic_layouts


def attach_section_layouts_to_vlm_analysis(
    analysis: Any,
    section_layouts: Mapping[str, Any],
) -> Any:
    """Attach fixed section layouts to an RCAIDE VLM analysis before Mission evaluation.

    Call this before mission initialization/evaluation. The wrapper captures the
    one-case base vortex distribution after RCAIDE initializes its static mesh,
    then replaces only the inviscid-wing evaluator. Surrogate mode and moving
    control surfaces are intentionally unsupported.

    The target wings' reference areas are updated. Aircraft-level reference
    area/chord/span remain caller-managed to preserve the chosen aircraft
    normalization convention.
    """
    if not section_layouts:
        raise ValueError("section_layouts must contain at least one target wing")
    if bool(getattr(analysis.settings, "use_surrogate", False)):
        raise NotImplementedError(
            "section-morphed Mission integration currently requires use_surrogate=False"
        )
    if getattr(analysis, "_section_morph_attached", False):
        raise ValueError("section layouts are already attached to this analysis")

    # Keep the numeric layout leaves in the analysis Data tree. RCAIDE's
    # compiled Mission residual discovers float inputs by walking analyses;
    # the VLM closure below references these same mutable Data objects.
    dynamic_section_layouts = _mutable_section_layouts(section_layouts)
    # Public, mutable layout leaves are available to design studies and
    # are also discovered by RCAIDE's compiled Mission input walker.
    analysis.section_morph_layouts = dynamic_section_layouts

    original_initialize = analysis.initialize

    def initialize_with_sections(vehicle: Any) -> Any:
        if bool(getattr(analysis.settings, "use_surrogate", False)):
            raise NotImplementedError(
                "section-morphed Mission integration requires use_surrogate=False"
            )
        result = original_initialize(vehicle)
        for wing_tag, layout in dynamic_section_layouts.items():
            wing = next((item for item in vehicle.wings if item.tag == wing_tag), None)
            if wing is None:
                raise KeyError(f"wing tag {wing_tag!r} was not found in vehicle.wings")
            if bool(getattr(wing, "vertical", False)):
                raise NotImplementedError("section-morphed Mission integration supports horizontal wings only")
            controls = getattr(wing, "control_surfaces", None)
            if controls is not None and len(list(controls)) > 0:
                raise NotImplementedError("moving control surfaces are not supported by the section Mission hook")
            reference = section_reference_values(
                layout, symmetric=bool(getattr(wing, "xz_plane_symmetric", False))
            )
            wing.areas.reference = reference["reference_area"]

        base_vd = analysis.vortex_distribution
        try:
            static_leading_edge_suction_multiplier = float(
                analysis.settings.leading_edge_suction_multiplier
            )
        except (AttributeError, TypeError, ValueError):
            static_leading_edge_suction_multiplier = None
        analysis.process.compute.lift.inviscid_wings = partial(
            evaluate_section_morphed_vlm_analysis,
            base_vd=base_vd,
            section_layouts=dynamic_section_layouts,
            static_leading_edge_suction_multiplier=static_leading_edge_suction_multiplier,
        )
        return result

    analysis.initialize = initialize_with_sections
    analysis._section_morph_attached = True
    analysis._section_morph_original_initialize = original_initialize
    return analysis
