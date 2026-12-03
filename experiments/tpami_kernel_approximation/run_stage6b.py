"""Run Stage 6B verification, a timing subset, or the gated development pilot."""

import argparse
import csv
import json
import platform
from itertools import combinations, product
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from . import learned as ld
from .numerics import BETAS
from .targets import development_targets
from .verify_stage6b import run as verify

BUDGETS = (1, 2, 4, 8)
EVALUATIONS = 120
MARGIN = 1e-4
STABILITY_MARGIN = MARGIN/10
CONTRASTS = (
    ("polynomial/quadratic", "step/sharp"),
    ("step/sharp", "texture/cycles_8"),
    ("texture/cycles_2", "texture/cycles_16"),
    ("interval/half_width_0.03125", "interval/half_width_0.125"),
    ("step/sharp", "step/smooth_transition"),
)
NAMES = tuple(dict.fromkeys(name for pair in CONTRASTS for name in pair))
TIMING_CASES = (("polynomial/quadratic", 1), ("polynomial/quadratic", 2), ("step/sharp", 2),
                ("interval/half_width_0.03125", 4), ("texture/cycles_8", 8))
DIAGNOSTIC_CASES = (("step/sharp", 2), ("interval/half_width_0.03125", 4), ("texture/cycles_8", 8))


def run_case(target, count, beta, bank, evaluations, cap, protocol):
    records, fixed = [], []
    for label, points in bank:
        run = ld.optimize(target, beta, points, evaluations, cap=cap)
        centers, widths = ld.unpack(points)
        row = dict(
            target=target.name, n_primitives=count, beta=beta, n_parameters=3*count+1,
            protocol=protocol, coefficient_cap=cap, start=label, start_centers=centers.tolist(),
            start_half_widths=widths.tolist(), initial_mse=run["initial"]["loss"],
            initial_inner_valid=run["initial"]["inner_valid"],
            **{k: v for k, v in run.items() if k not in ("best", "initial")},
        )
        if run["best"] is not None:
            row.update(ld.assess(target, beta, run["best"], cap=cap))
        if label.startswith("lattice_"):
            initial = ld.assess(target, beta, run["initial"], cap=cap)
            fixed.append(dict(target=target.name, n_primitives=count, beta=beta, protocol=protocol,
                              width_ratio=float(label.split("_")[1]), coefficient_cap=cap, **initial))
        records.append(row)
    valid = [r for r in records if r.get("inner_valid")]
    if not valid:
        raise RuntimeError(f"No feasible solution for {target.name}, N={count}, beta={beta}")
    best = min(valid, key=lambda r: r["training_mse"]).copy()
    initial_refs = [r for r in fixed if r["inner_valid"]]
    # Refined inequality is an independent audit, with a tolerance matching
    # the grid validity threshold. Training incumbent selection uses one objective.
    dominated = [r["width_ratio"] for r in initial_refs
                 if best["integrated_mse"] > r["integrated_mse"] + ld.GRID_TOL]
    curve = [min(r.get("training_mse", float("inf")) for r in records[:i])
             for i in range(1, len(records)+1)]
    best.update(
        restart_best_curve=[v if np.isfinite(v) else None for v in curve],
        feasible_fixed_reference_count=len(initial_refs),
        fixed_reference_check_passed=len(initial_refs) == len(fixed) and not dominated,
        violated_reference_width_ratios=dominated,
        best_fixed_admissible_mse=min((r["integrated_mse"] for r in initial_refs), default=None),
        optimization_limited=(best["projected_gradient"] > ld.OUTER_TOL or
                              best["termination"] != "converged"),
    )
    return records, best, fixed


def experiments(mode, targets, stage6a, numerical_only=False):
    cases = TIMING_CASES if mode == "timing" else tuple(product(NAMES, BUDGETS))
    rows, best_rows, fixed = [], [], []
    for name, count in cases:
        case_start = perf_counter()
        bank, _ = ld.starts(count)
        for beta in BETAS:
            r, b, f = run_case(targets[name], count, beta, bank, EVALUATIONS, ld.CAP, "primary")
            rows.extend(r)
            best_rows.append(b)
            fixed.extend(f)
            b["increased_budget_checked"] = (name, count) in DIAGNOSTIC_CASES
            b["increased_budget_improvement"] = None
            b["larger_cap_improvement"] = None
            b["larger_cap_improvement_with_primary_incumbent"] = None
            if b["increased_budget_checked"]:
                more_starts, _ = ld.starts(count, seed=608, random_only=2)
                for label, cap, design, evaluation_count in (
                    ("extended", ld.CAP, bank+more_starts, 2*EVALUATIONS),
                    ("cap4", 4.0, bank, EVALUATIONS),
                ):
                    r, new, f = run_case(targets[name], count, beta, design, evaluation_count, cap, label)
                    rows.extend(r)
                    best_rows.append(new)
                    fixed.extend(f)
                    change = b["integrated_mse"] - new["integrated_mse"]
                    if label == "extended":
                        b["increased_budget_improvement"] = change
                        b["optimization_limited"] |= change > STABILITY_MARGIN or new["grid_sensitive"]
                    else:
                        b["larger_cap_improvement"] = change
                        # The cap-2 result is also feasible at cap 4.
                        b["larger_cap_improvement_with_primary_incumbent"] = max(0., change)
        print(f"{name} N={count}: {perf_counter() - case_start:.2f} s", flush=True)
    data = dict(restarts=rows, best_fits=best_rows, admissible_fixed_fits=fixed,
                fixed_geometry_audit=[r for count in (1, 2, 4, 8, 16) for r in ld.starts(count)[1]])
    if not numerical_only:
        data["learned_pairwise"] = learned_pairs(best_rows)
        if stage6a:
            compare_to_stage6a(data, stage6a)
    return data


def learned_pairs(rows):
    by_case = {}
    for row in rows:
        key = (row["target"], row["n_primitives"], row["protocol"])
        by_case.setdefault(key, []).append(row)
    gaps = []
    for (name, count, protocol), fits in by_case.items():
        for left, right in combinations(fits, 2):
            gap = left["integrated_mse"] - right["integrated_mse"]
            sensitive = left["grid_sensitive"] or right["grid_sensitive"]
            limited = left["optimization_limited"] or right["optimization_limited"]
            preferred = (left if gap < 0 else right)["beta"] if abs(gap) > MARGIN else None
            gaps.append(dict(target=name, n_primitives=count, protocol=protocol,
                             left_beta=left["beta"], right_beta=right["beta"], delta_mse=gap,
                             raw_practical_preferred_beta=preferred, grid_sensitive=sensitive,
                             optimization_limited=limited))
    return gaps


def compare_to_stage6a(data, stage6a):
    fixed_a = {(r["target"], r["n_primitives"], r["width_ratio"], r["beta"]): r
               for r in stage6a["pilot_fits"]}
    best = {(r["target"], r["n_primitives"], r["beta"]): r
            for r in data["best_fits"] if r["protocol"] == "primary"}
    capped = {(r["target"], r["n_primitives"], r["width_ratio"], r["beta"]): r
              for r in data["admissible_fixed_fits"] if r["protocol"] == "primary"}
    comparison = []
    for key, row in fixed_a.items():
        name, count, ratio, beta = key
        if (name, count, beta) not in best:
            continue
        fit = best[name, count, beta]
        ref = capped.get(key)
        comparison.append(dict(
            target=name, n_primitives=count, width_ratio=ratio, beta=beta,
            fixed_admissible=ref is not None, stage6a_unbounded_mse=row["integrated_mse"],
            same_cap_fixed_mse=ref["integrated_mse"] if ref else None,
            learned_mse=fit["integrated_mse"],
            same_cap_mse_reduction=ref["integrated_mse"]-fit["integrated_mse"] if ref else None,
            optimization_limited=fit["optimization_limited"], grid_sensitive=fit["grid_sensitive"],
        ))
    reversals = []
    for (first, second), count, (left, right) in product(CONTRASTS, (*BUDGETS, 16), combinations(BETAS, 2)):
        ab = [(name, count, beta) for name in (first, second) for beta in (left, right)]
        fits = [best.get(k) for k in ab]
        present = all(fits)
        learned = [r["integrated_mse"] for r in fits] if present else [None]*4
        gap1, gap2 = (learned[0]-learned[1], learned[2]-learned[3]) if present else (None, None)
        raw_learned = practical_reversal(gap1, gap2) if present else None
        limited = present and any(r["optimization_limited"] for r in fits)
        sensitive = present and any(r["grid_sensitive"] for r in fits)
        for ratio in ld.LATTICE_RATIOS:
            a_keys = [(name, n, ratio, b) for name, n, b in ab]
            v = [fixed_a[key]["integrated_mse"] for key in a_keys]
            old1, old2 = v[0]-v[1], v[2]-v[3]
            v_cap = [capped.get(key) for key in a_keys]
            if all(v_cap):
                capped1 = v_cap[0]["integrated_mse"] - v_cap[1]["integrated_mse"]
                capped2 = v_cap[2]["integrated_mse"] - v_cap[3]["integrated_mse"]
            else:
                capped1 = capped2 = None
            reversals.append(dict(
                target_a=first, target_b=second, n_primitives=count, left_beta=left, right_beta=right,
                width_ratio=ratio, practical_margin=MARGIN, fixed_a_gap=old1, fixed_b_gap=old2,
                stage6a_reversal=practical_reversal(old1, old2),
                same_cap_fixed_a_gap=capped1, same_cap_fixed_b_gap=capped2,
                same_cap_fixed_reversal=practical_reversal(capped1, capped2) if all(v_cap) else None,
                learned_a_gap=gap1, learned_b_gap=gap2, raw_learned_reversal=raw_learned,
                learned_evaluated=present, grid_sensitive=sensitive if present else None,
                optimization_limited=limited if present else None,
                learned_status=("not_evaluated" if not present else "grid_sensitive" if sensitive else
                                "optimization_limited" if limited else "reversal" if raw_learned else
                                "no_practical_reversal"),
                same_direction_as_stage6a=bool(np.sign(gap1) == np.sign(old1) and np.sign(gap2) == np.sign(old2))
                if present else None,
                weaker_learned_gap_minus_fixed=(min(abs(gap1), abs(gap2)) - min(abs(old1), abs(old2)))
                if present else None,
            ))
    data.update(fixed_vs_learned=comparison, practical_reversals=reversals)


def practical_reversal(a, b):
    return bool((a > MARGIN and b < -MARGIN) or (b > MARGIN and a < -MARGIN))


def stage6a_inputs(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["pilot_fits"]
    by_key = {(r["target"], r["n_primitives"], r["width_ratio"], r["beta"]): r for r in rows}
    required = set(product(NAMES, (*BUDGETS, 16), ld.LATTICE_RATIOS, BETAS))
    if (not required.issubset(by_key) or len(by_key) != len(rows) or
            any(not r["solver_ok"] or not r["integration_ok"] for r in rows)):
        raise ValueError(f"Invalid or incomplete Stage 6A fixed-dictionary reference: {path}")
    return data


def write(output, tables, summary, stem="stage6b_summary", *, write_notes=True):
    for name, rows in tables.items():
        if not rows:
            continue
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (output/f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({k: json.dumps(v, allow_nan=False) if isinstance(v, (dict, list)) else v
                              for k, v in row.items()} for row in rows)
    (output/f"{stem}.json").write_text(
        json.dumps(dict(summary=summary, **tables), allow_nan=False, indent=2), encoding="utf-8")
    if write_notes:
        bullets = [f"- {key}: {value}" for key, value in summary.items()]
        (output/"timing_and_convergence.md").write_text(
            "# Stage 6B timing and convergence\n\n" + "\n".join(bullets) + "\n\n"
            "These are feasible numerical fits. The dense search gives a discrete optimum over sampled "
            "geometries and supplies no continuous-domain lower bound. See the individual restart, "
            "solver, and quadrature records for unresolved cases.\n", encoding="utf-8")


def summarize(mode, tables, elapsed, reference):
    summary = dict(mode=mode, elapsed_seconds=elapsed, stage6a_source=str(reference) if reference else None,
                   python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                   geometry_seed=607, diagnostic_seed=608, min_half_width=ld.MIN_WIDTH, max_half_width=ld.MAX_WIDTH,
                   coefficient_cap=ld.CAP, primary_eval_budget=EVALUATIONS,
                   fitting_gauss_order=ld.FITTING_ORDER, fitting_max_panel=ld.FITTING_MAX_PANEL,
                   projected_gradient_tol=ld.OUTER_TOL, grid_mse_tol=ld.GRID_TOL, practical_margin=MARGIN)
    if mode == "verify":
        gradients, dense, joints = (tables[k] for k in (
            "gradient_checks", "n1_discrete_search", "n2_joint_checks"))
        summary.update(
            gradient_failures=sum(r["status"] == "failed" for r in gradients),
            max_gradient_absolute_error=max(r["absolute_error"] for r in gradients),
            gradient_transition_rows=sum(r["active_set_changed"] for r in gradients),
            gradient_active_bound_rows=sum(r["active_bounds"] > 0 for r in gradients),
            n1_cases_where_search_beats_optimizer=sum(not r["agrees_with_or_beats_search"] for r in dense),
            n1_max_optimizer_minus_discrete=max(r["optimizer_minus_discrete"] for r in dense),
            n2_max_absolute_same_start_joint_gap=max(abs(r["joint_minus_reduced"]) for r in joints),
        )
        summary["passed_numerical_checks"] = (not summary["gradient_failures"] and
            not any(r["grid_sensitive"] for r in dense+joints) and
            all(any(r["beta"] == beta and r["status"] == "passed" and bool(r["active_bounds"]) == active
                    for r in gradients) for beta, active in product(BETAS, (False, True))))
    else:
        fits, restarts = tables["best_fits"], tables["restarts"]
        primary = [r for r in fits if r["protocol"] == "primary"]
        summary.update(
            restarts=len(restarts), best_primary_fits=len(primary),
            optimizer_evaluations=sum(r["evaluations"] for r in restarts),
            invalid_inner_evaluations=sum(r["invalid_inner_evaluations"] for r in restarts),
            grid_sensitive_primary_fits=sum(r["grid_sensitive"] for r in primary),
            optimization_limited_primary_fits=sum(r["optimization_limited"] for r in primary),
            feasible_reference_failures=sum(not r["fixed_reference_check_passed"] for r in fits),
            maximum_grid_envelope=max(r["grid_envelope"] for r in fits),
        )
        if mode == "timing":
            # Extrapolate the mean per timed target at each budget.
            # Preserve the measured diagonal diagnostic overhead.
            overall = sum(r["seconds"] for r in restarts)
            new_seconds = sum(
                sum(r["seconds"] for r in restarts
                    if r["protocol"] == "primary" and r["n_primitives"] == count) *
                (len(NAMES)/sum(n == count for _, n in TIMING_CASES)-1) for count in BUDGETS)
            summary["full_pilot_rough_seconds"] = elapsed + new_seconds*elapsed/overall
        summary["passed_numerical_checks"] = not any(summary[k] for k in (
            "feasible_reference_failures", "invalid_inner_evaluations", "grid_sensitive_primary_fits"))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("verify", "timing", "pilot"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stage6a", type=Path, help="Existing Stage 6A summary JSON")
    parser.add_argument("--numerical-only", action="store_true",
                        help="Run fits and diagnostics without calculating rankings or reversals")
    args = parser.parse_args()
    if args.mode == "pilot" and args.stage6a is None and not args.numerical_only:
        parser.error("--mode pilot requires --stage6a")
    stage6a = stage6a_inputs(args.stage6a) if args.stage6a else None
    args.output.mkdir(parents=True, exist_ok=False)
    targets = {t.name: t for t in development_targets()}
    start = perf_counter()
    tables = verify(targets, progress=lambda m: print(m, flush=True)) if args.mode == "verify" else (
        experiments(args.mode, targets, stage6a, args.numerical_only))
    summary = summarize(args.mode, tables, perf_counter()-start, args.stage6a)
    summary["numerical_only"] = args.numerical_only
    write(args.output, tables, summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["passed_numerical_checks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
