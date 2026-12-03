"""Numerical closure of the saved Stage 6B.2b interval candidate."""

import argparse
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.integrate import quad

from . import learned as ld
from .evaluation_refinement import ADAPTIVE_ATOL, REPLAY_ATOL, evaluate, independent_residual
from .numerics import BETAS
from .recover_stage6b2 import config
from .run_stage6b import NAMES, write
from .run_stage6b2 import metadata
from .run_stage6b2b import INTERVALS
from .targets import development_targets

FOCUS = ("interval/half_width_0.125", 1, 16)
CANDIDATE = "extension_paired/random_2707_10/reduced"
FULL_GRID = 262144
NEAR = 64*np.finfo(np.float64).eps
REPORT_NEAR = 1e-8


def breakpoints(target, fit):
    raw = sorted([-1., *target.breakpoints, *fit["centers"], 1.])
    edges = sorted(set(raw))
    duplicate = [{"point": x, "occurrences": raw.count(x)} for x in edges if raw.count(x) > 1]
    near = [{"left": a, "right": b, "gap": b-a, "tiny_panel_bound_used": bool(b-a <= NEAR),
             "float_midpoint_collapsed": (a+b)/2 in (a, b)}
            for a, b in zip(edges, edges[1:]) if b-a <= REPORT_NEAR]
    return edges, duplicate, near


def target_levels(target):
    edges = (-1., *target.breakpoints, 1.)
    return [(left, right, float(target.evaluate((left+right)/2)))
            for left, right in zip(edges, edges[1:])]


def analytic_panels(target, fit, edges, digits):
    """Integrate the squared beta-1 residual as a sum of exponentials."""
    if target.family != "interval":
        raise ValueError("Analytical closure requires the piecewise-constant interval target")
    with mp.workdps(digits):
        centers, widths, coefficients = ([mp.mpf(float(x)) for x in fit[k]]
                                         for k in ("centers", "half_widths", "coefficients"))
        rates = [mp.log(2)/h for h in widths]
        intervals = [(mp.mpf(a), mp.mpf(b), mp.mpf(y)) for a, b, y in target_levels(target)]
        values = []
        for left, right in zip(edges, edges[1:]):
            left, right = mp.mpf(left), mp.mpf(right)
            length, middle = right-left, (left+right)/2
            truth = next(y for a, b, y in intervals if a < middle < b)
            slope = [mp.mpf(0), *(k if middle < c else -k for k, c in zip(rates, centers))]
            # Anchor each exponential at the panel midpoint. expm1 handles
            # nearly equal rates and narrow panels without subtracting exponentials.
            amplitude = [coefficients[0]-truth, *(
                a*mp.exp(-k*abs(middle-c)) for a, k, c in zip(coefficients[1:], rates, centers))]
            terms = []
            for i, (a, k) in enumerate(zip(amplitude, slope)):
                for j in range(i, len(amplitude)):
                    z = (k+slope[j])*length/2
                    factor = (mp.expm1(z)-mp.expm1(-z))/(2*z) if z else mp.mpf(1)
                    terms.append((1 if i == j else 2)*a*amplitude[j]*factor)
            values.append(length*mp.fsum(terms)/2)
        return mp.fsum(values), values


def adaptive_legacy(target, fit, edges):
    """Capture warnings and QUADPACK's global error bookkeeping."""
    residual = independent_residual(target, fit, 1)
    value, error, info, *warnings = quad(lambda x: residual(x)**2/2, -1., 1., points=edges[1:-1],
                                         epsabs=1e-13, epsrel=1e-12, limit=1000, full_output=1)
    worst = sorted(range(info["last"]), key=lambda i: info["elist"][i], reverse=True)[:8]
    return dict(
        mse=value, error_estimate=error, warnings=warnings,
        subinterval_error_sum=math.fsum(info["elist"][:info["last"]]),
        initially_inflated_panels=[dict(left=float(a), right=float(b)) for i, (a, b) in
                                   enumerate(zip(info["pts"], info["pts"][1:])) if info["ndin"][i] == 1],
        largest_reported_panel_errors=[dict(left=float(info["alist"][i]), right=float(info["blist"][i]),
                                            contribution=float(info["rlist"][i]), error=float(info["elist"][i]),
                                            level=int(info["level"][i])) for i in worst],
    )


def adaptive_piecewise(target, fit, edges):
    residual = independent_residual(target, fit, 1)
    bound = (math.fsum(abs(x) for x in fit["coefficients"]) +
             max(abs(y) for _, _, y in target_levels(target)))**2/2
    panels = []
    for left, right in zip(edges, edges[1:]):
        if right-left <= NEAR:
            # There may be no representable interior x. Use a conservative
            # bound for the entire panel in this cross-check. The analytic
            # calculation integrates the exact interval independently.
            value, error, warning = 0., (right-left)*bound, []
            bounded = True
        else:
            value, error, _, *warning = quad(lambda x: residual(x)**2/2, left, right,
                                             epsabs=1e-13/len(edges), epsrel=1e-12, limit=200, full_output=1)
            bounded = False
        panels.append(dict(left=left, right=right, width=right-left, adaptive_mse_contribution=value,
                           error_or_bound=error, near_panel_bounded=bounded, warnings=warning))
    return math.fsum(p["adaptive_mse_contribution"] for p in panels), math.fsum(
        p["error_or_bound"] for p in panels), panels


def replay_estimates(target, row, thorough=False):
    fit = row | row["historical_estimates"] | {"grid_sensitive": row["historical_grid_sensitive"]}
    return evaluate(target, row["beta"], fit, max_grid=FULL_GRID, full_sweep=thorough)


def investigate(target, row):
    if row["beta"] != 1:
        raise ValueError("Closure fixture requires beta=1")
    edges, duplicates, near = breakpoints(target, row)
    legacy = adaptive_legacy(target, row, edges)
    piece, piece_error, panels = adaptive_piecewise(target, row, edges)
    low, _ = analytic_panels(target, row, edges, 60)
    high, analytic = analytic_panels(target, row, edges, 100)
    with mp.workdps(100):
        precision_delta = float(abs(high-low))
    high = float(high)
    for panel, answer in zip(panels, analytic):
        panel["analytic_mse_contribution"] = float(answer)
        panel["adaptive_minus_analytic"] = panel["adaptive_mse_contribution"] - float(answer)
    for panel in legacy["largest_reported_panel_errors"]:
        left, right = panel["left"], panel["right"]
        partition = [left, *(x for x in edges if left < x < right), right]
        exact = float(analytic_panels(target, row, partition, 60)[0]) if left < right else 0.
        panel["analytic_contribution"] = exact
        panel["reported_value_minus_analytic"] = panel["contribution"]-exact
    grid = replay_estimates(target, row, thorough=True)
    latest = [mse for size in (FULL_GRID//2, FULL_GRID) for mse in grid["grid_levels"][str(size)]]
    grid_error = max(abs(mse-high) for mse in latest)
    grid_spread = max(latest)-min(latest)
    gauss_discrepancy = abs(grid["integrated_mse"]-high)
    historical_difference = max(abs(grid["integrated_mse"]-row["integrated_mse"]),
                                abs(legacy["mse"]-row.get("adaptive_mse", legacy["mse"])))
    consistent = (row["feasible"] and grid["historical_replay_passed"] and
                  historical_difference <= REPLAY_ATOL and not grid["refined_grid_sensitive"] and
                  precision_delta <= ADAPTIVE_ATOL and gauss_discrepancy <= ADAPTIVE_ATOL and
                  max(grid_error, grid_spread) <= ld.GRID_TOL)
    piece_pass = (abs(piece-high) <= ADAPTIVE_ATOL and piece_error <= ADAPTIVE_ATOL and
                  not any(p["warnings"] for p in panels))
    return dict(
        candidate_id=row["candidate_id"], original_validated=row["validated"],
        original_adaptive_passed=row.get("adaptive_passed"),
        original_adaptive_error_estimate=row.get("adaptive_error_estimate"),
        original_estimates=row, historical_replay_abs_difference=historical_difference,
        exact_duplicate_breakpoints=duplicates, nearly_coincident_distinct_breakpoints=near,
        legacy_adaptive=legacy, piecewise_adaptive_mse=piece, piecewise_error_estimate_with_tiny_panel_bounds=piece_error,
        analytic_mse_60_digits=float(low), analytic_mse_100_digits=high, analytic_precision_delta=precision_delta,
        analytic_gauss_abs_difference=gauss_discrepancy, piecewise_check_passed=piece_pass,
        piecewise_adaptive_abs_difference=abs(piece-high), grid=grid, final_grid_analytic_max_error=grid_error,
        legacy_adaptive_minus_analytic=legacy["mse"]-high,
        legacy_error_estimate_exceeds_tolerance=legacy["error_estimate"] > ld.GRID_TOL,
        final_grid_spread=grid_spread, corroborated_estimate=bool(consistent),
        revised_validated=bool(consistent and piece_pass), panels=panels,
    )


def exclusion(candidate, incumbent):
    # Use a tolerance band of full width 2*GRID_TOL around each corroborated
    # MSE, not the optimistic raw QUADPACK or high-precision differences.
    excess = candidate["analytic_mse_100_digits"] - incumbent["analytic_mse_100_digits"]
    safely_dominated = (candidate["corroborated_estimate"] and incumbent["revised_validated"] and
                        excess > 2*ld.GRID_TOL)
    return dict(candidate_minus_incumbent_mse=excess, gap_after_two_error_allowances=excess-2*ld.GRID_TOL,
                safely_dominated=bool(safely_dominated),
                unresolved_candidate_search=not candidate["revised_validated"])


def registry_checks(data, recovery, targets):
    registry = {config(r): r for r in data["validated_incumbents"]}
    expected = set(product(NAMES, BETAS, (1, 2, 4, 8))) | set(product(INTERVALS, BETAS, (16,)))
    if registry.keys() != expected or len(data["validated_incumbents"]) != len(registry):
        raise ValueError("Expected exactly 102 unique full targeted registry entries")
    if len(data["interval_extension"]) != 6:
        raise ValueError("Expected all six N=16 extension checks")
    references = defaultdict(list)
    for r in recovery["replayed_fixed_references"] + data["same_cap_n16_references"]:
        references[config(r)].append(r)
    trials = defaultdict(list)
    for r in data["targeted_restarts"]:
        if r["validated"]:
            trials[config(r)].append(r)
    out, ref_out = [], []
    last = {}
    for key, row in sorted(registry.items()):
        name, beta, count = key
        target = targets[name]
        grid = replay_estimates(target, row)
        mse = grid["integrated_mse"]
        previous = last.get((name, beta))
        last[name, beta] = mse
        fixed = references[key]
        expected_fixed = {1: 1, 2: 2, 4: 3, 8: 3, 16: 3}[count]
        ref_valid = len(fixed) == expected_fixed and len({r["candidate_id"] for r in fixed}) == expected_fixed
        for r in fixed:
            scores = replay_estimates(target, r)
            passed = bool(r["feasible"] and (r.get("historical_inner_valid") or r.get("inner_valid")) and
                          scores["historical_replay_passed"] and not scores["refined_grid_sensitive"] and
                          mse <= scores["integrated_mse"]+ld.GRID_TOL)
            ref_valid &= passed
            ref_out.append(dict(target=name, beta=beta, n_primitives=count, candidate_id=r["candidate_id"],
                                fixed_mse=scores["integrated_mse"], incumbent_mse=mse, passed=passed))
        bound_ok = bool(all(-1-1e-12 <= x <= 1+1e-12 for x in row["centers"]) and
                        all(ld.MIN_WIDTH-1e-12 <= x <= ld.MAX_WIDTH+1e-12 for x in row["half_widths"]) and
                        all(abs(x) <= ld.CAP+1e-10 for x in row["coefficients"]))
        out.append(dict(
            target=name, beta=beta, n_primitives=count, candidate_id=row["candidate_id"], mse=mse,
            original_updated_optimization_class=row["updated_classification"],
            original_search_numerical_issues=row.get("search_numerical_issues", False),
            original_grid_envelope=row["refined_grid_envelope"], replayed_grid_envelope=grid["refined_grid_envelope"],
            numerical_valid=bool(row["validated"] and row["feasible"] and bound_ok and
                                 grid["historical_replay_passed"] and not grid["refined_grid_sensitive"] and
                                 abs(mse-row["integrated_mse"]) <= REPLAY_ATOL),
            previous_budget_mse=previous, original_monotonicity_passed=row["monotonicity_passed"],
            monotonicity_passed=previous is None or mse <= previous+ld.GRID_TOL,
            fixed_reference_check_passed=ref_valid,
            beats_saved_validated_trials=all(mse <= r["integrated_mse"] + ld.GRID_TOL for r in trials[key]),
        ))
    return out, ref_out


def close(data, recovery):
    targets = {t.name: t for t in development_targets()}
    summary = data["summary"]
    if summary["mode"] != "targeted" or not recovery["summary"]["passed"]:
        raise ValueError("Require a full Stage 6B.2b targeted report and its passing recovery")
    trials = data["targeted_restarts"]
    failures = [r for r in trials if not r["validated"]]
    if len(failures) != 1 or config(failures[0]) != FOCUS or failures[0]["candidate_id"] != CANDIDATE:
        raise ValueError("Expected the single historical flagged wide-interval candidate")
    incumbent, = [r for r in data["validated_incumbents"] if config(r) == FOCUS]
    affected = [r for r in trials if config(r) == FOCUS]
    if len(affected) != 17 or sum(r["validated"] for r in affected) != 16:
        raise ValueError("Unexpected attempt counts for the affected setting")
    candidate = investigate(targets[FOCUS[0]], failures[0])
    winner = investigate(targets[FOCUS[0]], incumbent)
    decision = exclusion(candidate, winner)
    registry, fixed = registry_checks(data, recovery, targets)
    focus_row = next(r for r in registry if config(r) == FOCUS)
    focus_row.update(
        closure_unresolved_candidate_search=decision["unresolved_candidate_search"],
        closure_selection_robust_to_flagged_candidate=decision["safely_dominated"],
    )
    for kind, result in (("candidate", candidate), ("incumbent", winner)):
        for panel in result["panels"]:
            panel["role"] = kind
    verdict = dict(
        original_gate_passed=summary["passed"], original_invalid_returned_candidates=len(failures),
        original_invalid_inner_evaluations=summary["invalid_inner_evaluations"],
        affected_attempts=len(affected), registry_count=len(registry),
        registry_numerical_passes=sum(r["numerical_valid"] for r in registry),
        registry_monotonicity_passes=sum(r["monotonicity_passed"] for r in registry),
        registry_fixed_reference_passes=sum(r["fixed_reference_check_passed"] for r in registry),
        n16_monotonicity_and_fixed_passes=sum(r["n_primitives"] == 16 and r["monotonicity_passed"] and
                                           r["fixed_reference_check_passed"] for r in registry),
        candidate_independently_validated=candidate["revised_validated"],
        independently_validated_incumbent=winner["revised_validated"],
        **decision, grid_tolerance=ld.GRID_TOL, incumbent_changed=False, optimization_evaluations=0,
    )
    verdict["registry_gate_passed"] = (winner["revised_validated"] and decision["safely_dominated"] and
                                      all(r["numerical_valid"] and r["monotonicity_passed"] and
                                          r["fixed_reference_check_passed"] and r["beats_saved_validated_trials"]
                                          for r in registry) and
                                      all(r["embedding_passed"] for r in data["interval_extension"]))
    verdict["passed"] = (verdict["registry_gate_passed"] and candidate["revised_validated"] and
                         not verdict["original_invalid_inner_evaluations"])
    return dict(frozen_investigation=[candidate, winner], local_panels=candidate["panels"]+winner["panels"],
                registry_closure=registry, fixed_reference_closure=fixed), verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--recovery", type=Path, help="Override the recorded path to the passing Stage 6B.2a recovery")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    entry = data["summary"]["inputs"]["recovery"]
    recovery_path = args.recovery or Path(entry["path"])
    source = metadata(recovery_path)
    if source["sha256"] != entry["sha256"]:
        parser.error("Recovery SHA-256 does not match the targeted report")
    recovery = json.loads(recovery_path.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=False)
    tables, summary = close(data, recovery)
    summary.update(targeted_source=metadata(args.input), recovery_source=source)
    write(args.output, tables, summary, stem="stage6b2b_closure")
    for case in tables["frozen_investigation"]:
        print(f"{case['candidate_id']}: MSE {case['analytic_mse_100_digits']:.12g} | "
              f"legacy estimate {case['legacy_adaptive']['error_estimate']:.3g} | "
              f"piecewise estimate {case['piecewise_error_estimate_with_tiny_panel_bounds']:.3g} | "
              f"validated={case['revised_validated']}", flush=True)
        for warning in case["legacy_adaptive"]["warnings"]:
            print("Legacy adaptive warning: " + " ".join(warning.split()))
    print(f"Registry {summary['registry_numerical_passes']}/{summary['registry_count']} | "
          f"N=16 checks {summary['n16_monotonicity_and_fixed_passes']}/6 | "
          f"robust selection={summary['safely_dominated']} | "
          f"unresolved candidate={summary['unresolved_candidate_search']} | "
          f"gate {'PASS' if summary['passed'] else 'FAIL'}")
    print(f"Report {args.output/'stage6b2b_closure.json'}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
