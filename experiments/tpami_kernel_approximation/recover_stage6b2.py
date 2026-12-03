"""Re-evaluate saved Stage 6B.2 models without running a coefficient solver."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import learned as ld
from .audit_stage6b_optimization import reliability
from .evaluation_refinement import ADAPTIVE_ATOL, OFFSETS, REPLAY_ATOL, evaluate, independent_check
from .run_stage6b import BUDGETS, MARGIN, NAMES, write
from .run_stage6b2 import metadata
from .targets import development_targets


def config(row):
    return row["target"], row["beta"], row["n_primitives"]


def identifier(row):
    return "/".join(row[k] for k in ("protocol", "source", "method"))


def best(rows, validated=True):
    return min((r for r in rows if r["feasible"] and r["historical_replay_passed"] and
                (not validated or not r["refined_grid_sensitive"])),
               key=lambda r: r["integrated_mse"], default=None)


def replay_candidate(target, original, focus, reference=False):
    beta = original["beta"]
    count = original["n_primitives"]
    centers, widths, coefficients = (np.asarray(original[k], dtype=np.float64)
                                     for k in ("centers", "half_widths", "coefficients"))
    if (centers.shape != (count,) or widths.shape != (count,) or coefficients.shape != (count+1,)
            or not np.isfinite(np.r_[centers, widths, coefficients]).all() or np.any(widths <= 0)):
        raise ValueError(f"Invalid saved geometry or coefficients for {config(original)}")
    within_bounds = bool(np.all(np.abs(centers) <= 1 + 1e-12) and
                         np.all((widths >= ld.MIN_WIDTH - 1e-12) & (widths <= ld.MAX_WIDTH + 1e-12)) and
                         np.all(np.abs(coefficients) <= ld.CAP + 1e-10))
    row = evaluate(target, beta, original, full_sweep=focus)
    row.update(
        target=target.name, beta=beta, n_primitives=original["n_primitives"],
        candidate_id=f"fixed/{original['width_ratio']:g}" if reference else identifier(original),
        protocol="same_cap_fixed_fit" if reference else original["protocol"],
        feasible=original["feasible"] and within_bounds, historical_feasible=original["feasible"],
        historical_inner_valid=original["inner_valid"], within_current_bounds=within_bounds,
        projected_gradient=original["projected_gradient"],
        cancellation_fraction=original["cancellation_fraction"], checked_adaptively=focus,
        termination=original.get("termination", "fixed_geometry"),
        invalid_inner_evaluations=original.get("invalid_inner_evaluations", 0),
    )
    panels = []
    if focus:
        adaptive = independent_check(target, original, beta)
        panels = adaptive.pop("panels")
        discrepancy = abs(row["integrated_mse"] - adaptive["adaptive_mse"])
        passed = discrepancy <= ADAPTIVE_ATOL and adaptive["adaptive_error_estimate"] <= ADAPTIVE_ATOL
        last = row["grid_levels"][str(max(map(int, row["grid_levels"])))]
        finest_error = max(abs(x-adaptive["adaptive_mse"]) for x in last)
        under_resolved = (row["historical_grid_sensitive"] and row["historical_replay_passed"] and
                          passed and finest_error <= ld.GRID_TOL and not row["refined_grid_sensitive"] and
                          abs(row["replayed_historical_estimates"]["training_mse"] -
                              adaptive["adaptive_mse"]) <= ADAPTIVE_ATOL)
        row.update(adaptive, adaptive_abs_difference=discrepancy, adaptive_passed=passed,
                   finest_grid_adaptive_max_error=finest_error,
                   diagnosis=("historical_uniform_grid_underresolution" if under_resolved else
                              "agrees_with_adaptive" if passed and not row["historical_grid_sensitive"] else
                              "unresolved"))
        row["refined_grid_sensitive"] |= (not passed or finest_error > ld.GRID_TOL or
                                          row["historical_grid_sensitive"] and not under_resolved)
    return row, panels


def audit_selection(case, candidates, references, previous):
    original_id = identifier(case["selected"])
    earlier = next((r for r in candidates if r["candidate_id"] == original_id), None)
    old_source_matches = earlier is not None and abs(
        earlier["integrated_mse"] - case["selected"]["integrated_mse"]) <= REPLAY_ATOL
    selected = best(candidates)
    raw = best(candidates, validated=False)
    if (selected and old_source_matches and earlier["feasible"] and earlier["historical_replay_passed"] and
            not earlier["refined_grid_sensitive"] and
            earlier["integrated_mse"] <= selected["integrated_mse"] + REPLAY_ATOL):
        selected = earlier
    gain = case["selected"]["integrated_mse"] - selected["integrated_mse"] if selected else None
    reduction = previous["integrated_mse"]-selected["integrated_mse"] if previous and selected else None
    expected_refs = {1: 1, 2: 2, 4: 3, 8: 3}[case["n_primitives"]]
    fixed_ok = bool(selected and len(references) == expected_refs and all(
        r["feasible"] and r["historical_inner_valid"] and r["historical_replay_passed"] and
        not r["refined_grid_sensitive"] and
        selected["integrated_mse"] <= r["integrated_mse"]+ld.GRID_TOL for r in references))
    paired = best([r for r in candidates if r["protocol"] == "paired"])
    gains = {}
    if paired:
        for protocol in ("nested", "additional_starts", "extended_budget", "independent", "n1_search"):
            alternative = best([r for r in candidates if r["protocol"] == protocol])
            gains[protocol] = paired["integrated_mse"]-alternative["integrated_mse"] if alternative else None
    invalid = case["invalid_inner_evaluations"]
    empirical = (reliability(paired | {"grid_sensitive": paired["refined_grid_sensitive"],
                                      "invalid_inner_evaluations": invalid},
                             (max(0., g) if g is not None else None for g in gains.values()))
                 if paired else "numerically_unresolved")
    if gain is not None and gain >= MARGIN:
        empirical = "practical_optimization_uncertainty"
    return dict(
        target=case["target"], beta=case["beta"], n_primitives=case["n_primitives"],
        historical_selected_id=original_id, historical_selected_mse=case["selected"]["integrated_mse"],
        historical_best_unfiltered_source=case["best_unfiltered_source"],
        historical_best_unfiltered_grid_sensitive=case["best_unfiltered_grid_sensitive"],
        historical_numerical_validation_passed=case["numerical_validation_passed"],
        historical_monotonicity_passed=case["monotonicity_passed"],
        historical_fixed_reference_check_passed=case["fixed_reference_check_passed"],
        historical_primary_optimization_limited=case["primary_optimization_limited"],
        historical_empirical_classification=case["empirical_classification"],
        revised_primary_optimization_limited=bool(
            not paired or paired["termination"] != "converged" or paired["projected_gradient"] > ld.OUTER_TOL),
        revised_empirical_classification=empirical, revised_gains_vs_paired=gains,
        revised_selected=selected, revised_selected_id=selected["candidate_id"] if selected else None,
        revised_selected_mse=selected["integrated_mse"] if selected else None,
        revised_unfiltered_id=raw["candidate_id"] if raw else None,
        revised_numerical_validation_passed=bool(old_source_matches and not invalid and raw and
                                               not raw["refined_grid_sensitive"] and all(
                                                   r["historical_replay_passed"] for r in candidates)),
        selection_changed=bool(selected and selected["candidate_id"] != original_id),
        selected_mse_reduction=gain, previous_budget_mse_reduction=reduction,
        revised_monotonicity_passed=bool(selected and (
            case["n_primitives"] == 1 or reduction is not None and reduction >= -ld.GRID_TOL)),
        revised_fixed_reference_check_passed=fixed_ok,
    )


def recover(data):
    targets = {t.name: t for t in development_targets()}
    cases = {config(c): c for c in data["best_fits"]}
    if not cases or len(cases) != len(data["best_fits"]):
        raise ValueError("Expected unique Stage 6B.2 learned pilot configurations")
    if data["summary"]["mode"] == "pilot" and len(cases) != len(NAMES)*3*len(BUDGETS):
        raise ValueError("The full expanded pilot must provide all 96 configurations")
    originals = defaultdict(list)
    fixed = defaultdict(list)
    for row in data["restarts"]:
        if "centers" in row:
            originals[config(row)].append(row)
    for row in data["same_cap_fixed_fits"]:
        fixed[config(row)].append(row)
    candidate_rows, fixed_rows, local_panels, selection, sweep = [], [], [], [], []
    incumbents = {}
    for key in sorted(cases):
        name, beta, count = key
        rows = originals[key]
        if len({identifier(row) for row in rows}) != len(rows):
            raise ValueError(f"Ambiguous restart identities for {key}")
        case = cases[key]
        focus_case = any(r["grid_sensitive"] for r in rows)
        candidates = []
        for original in rows:
            historically_selected = identifier(original) == identifier(case["selected"])
            focus = original["grid_sensitive"] or (focus_case and historically_selected)
            row, panels = replay_candidate(targets[name], original, focus)
            row["is_historical_selection"] = historically_selected
            candidates.append(row)
            for panel in panels:
                local_panels.append(dict(target=name, beta=beta, n_primitives=count,
                                         candidate_id=row["candidate_id"], **panel))
            if focus:
                for size, estimates in row["grid_levels"].items():
                    for offset, estimate in zip(OFFSETS, estimates):
                        sweep.append(dict(target=name, beta=beta, n_primitives=count, candidate_id=row["candidate_id"],
                                          cells=int(size), offset=offset, mse=estimate,
                                          signed_adaptive_error=estimate-row["adaptive_mse"]))
        references = [replay_candidate(targets[name], r, False, reference=True) for r in fixed[key]]
        references = [row for row, _ in references]
        result = audit_selection(case, candidates, references, incumbents.get((name, beta)))
        incumbents[name, beta] = result["revised_selected"]
        selection.append(result)
        candidate_rows.extend(candidates)
        fixed_rows.extend(references)
        print(f"{name} beta={beta} N={count}: {len(candidates)} candidates, "
              f"{sum(r['historical_grid_sensitive'] for r in candidates)} historical flags", flush=True)
    tables = dict(replayed_candidates=candidate_rows, replayed_fixed_references=fixed_rows,
                  selection_recovery=selection, focused_grid_sweep=sweep, focused_local_panels=local_panels)
    historical = [r for r in candidate_rows if r["historical_grid_sensitive"]]
    unresolved = sum(r["refined_grid_sensitive"] or not r["historical_replay_passed"] or
                     (r["historical_feasible"] and not r["within_current_bounds"])
                     for r in candidate_rows+fixed_rows)
    summary = dict(
        configurations=len(cases), candidates=len(candidate_rows), focus_adaptive_checks=sum(
            r["checked_adaptively"] for r in candidate_rows), historical_grid_sensitive_candidates=len(historical),
        confirmed_uniform_underresolution=sum(r.get("diagnosis") == "historical_uniform_grid_underresolution"
                                              for r in historical),
        historical_passed=data["summary"]["passed"],
        historical_numerical_passes=sum(r["historical_numerical_validation_passed"] for r in selection),
        revised_numerical_passes=sum(r["revised_numerical_validation_passed"] for r in selection),
        revised_monotonicity_passes=sum(r["revised_monotonicity_passed"] for r in selection),
        revised_fixed_reference_passes=sum(r["revised_fixed_reference_check_passed"] for r in selection),
        unresolved_candidates_or_references=unresolved, changed_selections=sum(r["selection_changed"] for r in selection),
        revised_optimization_classes=dict(Counter(r["revised_empirical_classification"] for r in selection)),
        maximum_replay_difference=max(r["replay_max_abs_difference"] for r in candidate_rows+fixed_rows),
        grid_tolerance=ld.GRID_TOL, practical_margin=MARGIN, optimization_evaluations=0,
    )
    summary["passed"] = not unresolved and all(
        summary[key] == len(cases) for key in ("revised_numerical_passes", "revised_monotonicity_passes",
                                              "revised_fixed_reference_passes"))
    return tables, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Existing Stage 6B.2 pilot JSON")
    parser.add_argument("--output", required=True, type=Path, help="New recovery output directory")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    tables, summary = recover(data)
    summary.update(source=metadata(args.input), elapsed_seconds=perf_counter()-start)
    write(args.output, tables, summary, stem="stage6b2a_recovery")
    print()
    print("Stage 6B.2a recovery summary")
    print(f"Historical sensitive candidates {summary['historical_grid_sensitive_candidates']}, "
          f"confirmed evaluation under-resolution {summary['confirmed_uniform_underresolution']}")
    print(f"Numerical {summary['revised_numerical_passes']}/{summary['configurations']}, "
          f"monotonic {summary['revised_monotonicity_passes']}/{summary['configurations']}, "
          f"same-cap fixed references {summary['revised_fixed_reference_passes']}/{summary['configurations']}")
    for r in tables["selection_recovery"]:
        if r["selection_changed"]:
            print(f"{r['target']} beta={r['beta']} N={r['n_primitives']}: "
                  f"{r['historical_selected_mse']:.12g} -> {r['revised_selected_mse']:.12g} "
                  f"({r['revised_selected_id']})")
    print(f"Changed selections {summary['changed_selections']}, "
          f"unresolved candidates/references {summary['unresolved_candidates_or_references']}, "
          f"gate {'PASS' if summary['passed'] else 'FAIL'}")
    print(f"Report {args.output/'stage6b2a_recovery.json'}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
