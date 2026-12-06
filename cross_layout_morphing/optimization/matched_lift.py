"""Matched-lift, host-side search for cross-layout aerodynamic candidates.

At fixed dynamic pressure, matching CL*S matches lift, and minimizing CDi*S
minimizes induced drag. No trim, viscous drag, or mission model is implied.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Any

import numpy as np


class LiftTargetUnreachable(ValueError):
    """The requested lift is not bracketed within the allowed incidence range."""


@dataclass(frozen=True)
class MatchedLiftResult:
    angle_of_attack_deg: float
    lift_area_m2: float
    induced_drag_area_m2: float
    lift_error_m2: float
    evaluations: int
    coefficients: dict[str, float]


def solve_matched_lift(
    evaluate: Callable[[float], Mapping[str, Any]],
    target_lift_area_m2: float,
    *,
    angle_bounds_deg: tuple[float, float] = (-2.0, 10.0),
    lift_tolerance_m2: float = 1e-3,
    max_iterations: int = 40,
) -> MatchedLiftResult:
    """Bracket and solve CL*S=target using safeguarded secant/bisection.

    evaluate(angle_deg) must return CLift, CDrag_induced, CM and reference_area.
    The target is L/q, not CL; all candidates must share dynamic pressure.
    Bounds are a numerical VLM operating interval, not a stall criterion.
    """
    target = float(target_lift_area_m2)
    low, high = map(float, angle_bounds_deg)
    tol = float(lift_tolerance_m2)
    if not np.isfinite(target) or target <= 0:
        raise ValueError("target_lift_area_m2 must be finite and positive.")
    if not np.isfinite([low, high]).all() or low >= high:
        raise ValueError("angle bounds must be finite and strictly increasing.")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("lift_tolerance_m2 must be finite and positive.")
    if isinstance(max_iterations, bool) or int(max_iterations) != max_iterations or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer.")
    evaluations = 0

    def sample(angle):
        nonlocal evaluations
        raw = evaluate(float(angle))
        evaluations += 1
        values = {k: float(raw[k]) for k in ("CLift", "CDrag_induced", "CM", "reference_area")}
        if not np.isfinite(list(values.values())).all() or values["reference_area"] <= 0:
            raise RuntimeError("Nonfinite coefficients or invalid reference area.")
        if values["CDrag_induced"] < -1e-8:
            raise RuntimeError("Native solver returned negative induced drag.")
        area = values["reference_area"]
        lift = area * values["CLift"]
        drag = area * values["CDrag_induced"]
        if not np.isfinite([lift, drag]).all():
            raise RuntimeError("Nonfinite dimensional aerodynamic quantities.")
        return MatchedLiftResult(float(angle), lift, drag, lift-target, evaluations, values)

    a, b = sample(low), sample(high)
    if abs(a.lift_error_m2) <= tol:
        return a
    if abs(b.lift_error_m2) <= tol:
        return b
    if np.sign(a.lift_error_m2) == np.sign(b.lift_error_m2):
        raise LiftTargetUnreachable(
            f"Target L/q={target:g} m2 not bracketed: "
            f"{a.lift_area_m2:g}, {b.lift_area_m2:g} m2 at {low:g}, {high:g} deg."
        )
    for _ in range(int(max_iterations)):
        span = b.angle_of_attack_deg - a.angle_of_attack_deg
        angle = a.angle_of_attack_deg - a.lift_error_m2 * span / (
            b.lift_error_m2 - a.lift_error_m2
        )
        # Avoid stagnation at a bracket endpoint while allowing fast secant
        # convergence for the approximately linear VLM lift curve.
        if not a.angle_of_attack_deg + 0.05*span < angle < b.angle_of_attack_deg - 0.05*span:
            angle = 0.5*(a.angle_of_attack_deg+b.angle_of_attack_deg)
        c = sample(angle)
        if abs(c.lift_error_m2) <= tol:
            return c
        if np.sign(c.lift_error_m2) == np.sign(a.lift_error_m2):
            a = c
        else:
            b = c
    raise RuntimeError("Matched-lift solve did not converge within the iteration budget.")


def search_matched_lift_candidates(
    evaluate_design: Callable[[float, float], Mapping[str, Any]],
    morph_fractions,
    tip_twists_deg,
) -> dict[str, Any]:
    """Deterministic two-variable sampled search with explicit infeasible records.

    evaluate_design returns a report with feasible and, if feasible,
    induced_drag_area_m2. Endpoints use zero twist because the shape
    perturbation is required to vanish there. The result is a sampled
    optimum, never a claim of continuous/global optimality.
    """
    fractions = sorted(set(float(x) for x in morph_fractions))
    twists = sorted(set(float(x) for x in tip_twists_deg) | {0.0})
    if not fractions or not np.isfinite(fractions).all() or fractions[0] < 0 or fractions[-1] > 1:
        raise ValueError("morph fractions must lie in [0, 1].")
    if not np.isfinite(twists).all():
        raise ValueError("tip twists must be finite.")
    reports = []
    for alpha in fractions:
        for twist in ([0.0] if alpha in (0.0, 1.0) else twists):
            result = dict(evaluate_design(alpha, twist))
            result.update(morph_fraction=alpha, tip_twist_design_deg=twist)
            if not isinstance(result.get("feasible"), bool):
                raise ValueError("Each design report must declare boolean feasibility.")
            if result["feasible"] and not np.isfinite(float(result["induced_drag_area_m2"])):
                raise ValueError("Feasible candidates must report finite induced drag area.")
            reports.append(result)
    feasible = [r for r in reports if r["feasible"]]
    baseline = [r for r in feasible if r["tip_twist_design_deg"] == 0.0]
    key = lambda r: (r["induced_drag_area_m2"], abs(r["tip_twist_design_deg"]), r["morph_fraction"])
    return {
        "candidate_count": len(reports),
        "feasible_count": len(feasible),
        "best": min(feasible, key=key) if feasible else None,
        "best_zero_twist": min(baseline, key=key) if baseline else None,
        "candidates": reports,
    }
