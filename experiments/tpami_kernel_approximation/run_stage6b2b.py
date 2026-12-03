"""Targeted CPU reliability checks on the validated Stage 6B.2a registry."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import learned as ld
from .evaluation_refinement import REPLAY_ATOL
from .numerics import BETAS
from .recover_stage6b2 import config, replay_candidate
from .run_stage6b import MARGIN, NAMES, STABILITY_MARGIN, stage6a_inputs, write
from .run_stage6b2 import embed, geometry_of, metadata, verify_embedding
from .targets import development_targets

PRIORITY = (("texture/cycles_8", 2), ("texture/cycles_16", 4))
INTERVALS = ("interval/half_width_0.03125", "interval/half_width_0.125")
RANDOM_SEEDS = (2607, 2608)
FREQUENCY_SEEDS = (2667, 2668)
EXTENSION_SEED = 2707
BUDGET = 2000


def frequency_starts(count, cycles, seed, size):
    """Common antinode-based geometry bank for the frozen cosine targets."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, count, cycles]))
    wavelength = 2/cycles
    # The frozen textures use cos(pi*cycles*x + 0.37).
    extrema = (np.arange(-cycles, cycles+1) - .37/np.pi)/cycles
    extrema = extrema[(extrema > -1) & (extrema < 1)]
    for i in range(size):
        centers = np.sort(np.clip(rng.choice(extrema, count, replace=False) +
                                  rng.uniform(-.08, .08, count)*wavelength, -1., 1.))
        widths = np.clip(wavelength*rng.uniform(.04, .35, count), ld.MIN_WIDTH, ld.MAX_WIDTH)
        yield f"antinode_{seed}_{i}", ld.pack(centers, widths)


def banks(name, count, timing=False):
    size = 1 if timing else 32
    frequencies = 1 if timing else 8
    cycles = int(name.rsplit("_", 1)[1])
    random = [(f"random_{seed}", ld.starts(count, seed=seed, random_only=size)[0], "reduced")
              for seed in RANDOM_SEEDS]
    frequency = [(f"frequency_{seed}", list(frequency_starts(count, cycles, seed, frequencies)), "reduced")
                 for seed in FREQUENCY_SEEDS]
    shared_start = frequency[0][1][:1]
    return random + frequency + [("independent_"+method, shared_start, method)
                                 for method in ("joint", "powell")]


def read_registry(pilot_path, recovery_path, full):
    pilot, recovery = (json.loads(path.read_text(encoding="utf-8")) for path in (pilot_path, recovery_path))
    summary = recovery["summary"]
    if not summary["passed"] or summary["unresolved_candidates_or_references"]:
        raise ValueError("Expected a successful Stage 6B.2a recovery with no unresolved candidates")
    if summary["source"]["sha256"] != metadata(pilot_path)["sha256"]:
        raise ValueError("Recovery provenance does not match the supplied original pilot")
    recovered = {config(row): row for row in recovery["selection_recovery"]}
    original = {config(row): row for row in pilot["best_fits"]}
    if recovered.keys() != original.keys() or len(recovered) != len(recovery["selection_recovery"]):
        raise ValueError("Original and recovered configurations must match exactly")
    expected = set(product(NAMES, BETAS, (1, 2, 4, 8)))
    if full and recovered.keys() != expected:
        raise ValueError("The complete investigation requires all 96 validated configurations")
    registry, audit = {}, []
    for key, row in recovered.items():
        selected = row["revised_selected"]
        if (not row["revised_numerical_validation_passed"] or
                not row["revised_monotonicity_passed"] or not row["revised_fixed_reference_check_passed"] or
                not selected or selected["refined_grid_sensitive"] or not selected["feasible"]):
            raise ValueError(f"Invalid recovered incumbent for {key}")
        registry[key] = dict(selected) | {"validated": True, "retention_source": "stage6b2a"}
        audit.append(dict(
            target=key[0], beta=key[1], n_primitives=key[2], incumbent_mse=selected["integrated_mse"],
            original_classification=original[key]["empirical_classification"],
            original_primary_limited=original[key]["primary_optimization_limited"],
            recovered_classification=row["revised_empirical_classification"],
            recovered_primary_limited=row["revised_primary_optimization_limited"],
            recovered_selected_changed=row["selection_changed"],
            recovered_projected_gradient=selected["projected_gradient"],
            recovered_termination=selected["termination"],
            incumbent_stationarity_unresolved=selected["projected_gradient"] > ld.OUTER_TOL,
        ))
    return registry, audit


def evaluate_fit(target, beta, fit, protocol, label, method, run=None):
    count = len(fit["geometry"])//2
    legacy = ld.assess(target, beta, fit)
    identity = dict(target=target.name, n_primitives=count, beta=beta,
                    protocol=protocol, source=label, method=method)
    saved = identity | legacy
    if run:
        saved.update(termination=run["termination"], invalid_inner_evaluations=run["invalid_inner_evaluations"])
    checked, _ = replay_candidate(target, saved, focus=legacy["grid_sensitive"])
    return identity | checked | dict(
        validated=checked["feasible"] and checked["historical_replay_passed"] and
        not checked["refined_grid_sensitive"],
        n_width_bounds=legacy["n_width_bounds"], n_center_bounds=legacy["n_center_bounds"],
        n_active_coeff_bounds=legacy["n_active_coeff_bounds"], n_inactive=legacy["n_inactive"],
        inner_kkt=fit["inner_kkt"], inner_valid=fit["inner_valid"],
    )


def attempt(target, beta, protocol, label, point, method, budget):
    began = perf_counter()
    run = ld.optimize(target, beta, point, budget, joint=method == "joint", gradient_free=method == "powell")
    centers, widths = ld.unpack(point)
    outcome = dict(
        target=target.name, beta=beta, n_primitives=len(centers), protocol=protocol, source=label,
        method=method, start_centers=centers.tolist(), start_half_widths=widths.tolist(),
        **{k: v for k, v in run.items() if k not in ("best", "initial")},
        initial_training_mse=run["initial"]["loss"], validated=False,
    )
    if run["best"] is not None:
        outcome.update(evaluate_fit(target, beta, run["best"], protocol, label, method, run))
    outcome["wall_seconds"] = perf_counter()-began
    return outcome


def keep(incumbent, row):
    if row["validated"] and (incumbent is None or row["integrated_mse"] < incumbent["integrated_mse"]-REPLAY_ATOL):
        return row
    return incumbent


def change(before, after):
    return before["integrated_mse"] - after["integrated_mse"] if before and after else None


def stationarity_check(target, beta, saved, budget):
    start = geometry_of(saved)
    fit = ld.fit_geometry(target, start, beta, coefficients=saved["coefficients"])
    pg = ld.projected_norm(start, fit["gradient"], ld.bounds(len(start)//2))
    if abs(fit["loss"]-saved["integrated_mse"]) > ld.GRID_TOL or not fit["feasible"]:
        raise ValueError("Recovered incumbent did not replay before stationarity check")
    result = attempt(target, beta, "stationarity", "recovered_incumbent", start, "reduced", budget)
    valid = result["validated"]
    audit = dict(before_projected_gradient=pg, before_coefficient_kkt=fit["inner_kkt"],
                 after_projected_gradient=result.get("projected_gradient"),
                 after_coefficient_kkt=result.get("inner_kkt"), polished_candidate_valid=valid,
                 stationarity_improved=bool(valid and result["projected_gradient"] < pg),
                 full_first_order_check_passed=bool(valid and result["projected_gradient"] <= ld.OUTER_TOL
                                                   and result["inner_kkt"] <= ld.KKT_TOL),
                 polished_mse_gain=change(saved, result) if valid else None)
    return result, audit


def interval_references(target, beta, earlier, stage6a_index):
    point, coef = embed(earlier, 16)
    check = verify_embedding(target, beta, earlier, point, coef)
    embedded_fit = ld.fit_geometry(target, point, beta, coefficients=coef)
    embedded = evaluate_fit(target, beta, embedded_fit, "nested_embedding", "n8_incumbent", "supplied")
    check["independent_mse_difference"] = embedded["integrated_mse"]-earlier["integrated_mse"]
    check["embedding_passed"] &= embedded["validated"] and abs(check["independent_mse_difference"]) <= ld.GRID_TOL
    bank, widths = ld.starts(16, size=16, seed=EXTENSION_SEED)
    references = []
    for row in widths:
        ratio = row["width_ratio"]
        initial = next(x for label, x in bank if label == f"lattice_{ratio:g}")
        fit = ld.fit_geometry(target, initial, beta)
        reference = evaluate_fit(target, beta, fit, "same_cap_fixed", f"lattice_{ratio:g}", "inner")
        reference.update(width_ratio=ratio, half_width=row["half_width"], admissible=row["admissible"],
                         stage6a_unbounded_mse=stage6a_index[target.name, beta, 16, ratio],
                         coefficient_solver_calls=fit["coefficient_solver_calls"])
        references.append(reference)
    return embedded, point, check, bank, references


def classification(selected, issues, gains, exhausted):
    if issues or selected is None:
        return "numerically_unresolved"
    largest = max((g for g in gains if g is not None), default=0)
    if largest >= MARGIN:
        return "practical_optimization_uncertainty"
    if largest >= STABILITY_MARGIN:
        return "empirical_optimization_uncertainty"
    if selected["projected_gradient"] > ld.OUTER_TOL or selected.get("inner_kkt", 0) > ld.KKT_TOL:
        return "stationarity_unresolved"
    if exhausted:
        return "budget_exhausted_negligible_observed_change"
    return "empirically_stable_on_checked_diagnostics"


def run_bank(target, beta, protocol, starts, method, budget, incumbent, previous_count=0):
    before = incumbent
    rows, curve = [], []
    for index, (label, point) in enumerate(starts, start=1):
        row = attempt(target, beta, protocol, label, point, method, budget)
        incumbent = keep(incumbent, row)
        rows.append(row)
        curve.append(dict(target=target.name, beta=beta, n_primitives=row["n_primitives"],
                          protocol=protocol, restart_in_bank=index, cumulative_restarts=previous_count+index,
                          best_mse=incumbent["integrated_mse"] if incumbent else None,
                          best_id=incumbent["candidate_id"] if incumbent else None))
    bank = curve[0] | dict(
        restart_in_bank=len(rows), cumulative_restarts=previous_count+len(rows),
        best_mse=incumbent["integrated_mse"] if incumbent else None,
        best_id=incumbent["candidate_id"] if incumbent else None,
        bank_gain=change(before, incumbent), valid_restarts=sum(r["validated"] for r in rows),
        best_bank_mse=min((r["integrated_mse"] for r in rows if r["validated"]), default=None),
        evaluations=sum(r["evaluations"] for r in rows), seconds=sum(r["wall_seconds"] for r in rows),
    )
    return incumbent, rows, curve, bank


def compare_existing(target, beta, count, saved, timing, budget):
    incumbent = saved
    all_rows, curves, reports = [], [], []
    plan = banks(target.name, count, timing) if (target.name, count) in PRIORITY else []
    for protocol, starts, method in plan:
        incumbent, rows, curve, bank = run_bank(target, beta, protocol, starts, method,
                                                budget, incumbent, len(all_rows))
        if method != "reduced":
            for row in rows:
                reduced = next(r for r in all_rows if r["source"] == row["source"] and r["method"] == "reduced")
                row["same_start_reduced_mse"] = reduced.get("integrated_mse")
                row["independent_minus_reduced_mse"] = (change(row, reduced)
                                                         if row["validated"] and reduced["validated"] else None)
        all_rows.extend(rows)
        curves.extend(curve)
        reports.append(bank)
    polished, check = stationarity_check(target, beta, saved, budget)
    incumbent = keep(incumbent, polished)
    all_rows.append(polished)
    curves.append(dict(target=target.name, beta=beta, n_primitives=count, protocol="stationarity",
                       restart_in_bank=1, cumulative_restarts=len(all_rows),
                       best_mse=incumbent["integrated_mse"], best_id=incumbent["candidate_id"]))
    check.update(target=target.name, beta=beta, n_primitives=count,
                 polished_selected=incumbent is polished)
    return incumbent, all_rows, curves, reports, check


def extend_interval(target, beta, old, stage6a, timing, budget):
    incumbent, point, check, bank, references = interval_references(target, beta, old, stage6a)
    embedded = incumbent
    for row in references:
        incumbent = keep(incumbent, row)
    fixed_check = all(r["validated"] and r["inner_valid"] and r["admissible"] for r in references)
    if timing:
        # Time one random N=16 start and the nested refinement, apart from fixed references.
        bank = [next((label, x) for label, x in bank if label.startswith("random_"))]
    plan = [("nested_refit", [("n8_embedded", point)]), ("extension_paired", bank)]
    rows, curves, reports = [], [], []
    for protocol, starts in plan:
        incumbent, new_rows, curve, report = run_bank(target, beta, protocol, starts, "reduced",
                                                       budget, incumbent, len(rows))
        rows.extend(new_rows)
        curves.extend(curve)
        reports.append(report)
    check.update(
        target=target.name, beta=beta, n_primitives=16, n8_mse=old["integrated_mse"],
        n16_mse=incumbent["integrated_mse"], n8_embedding=embedded,
        monotonicity_passed=incumbent["validated"] and incumbent["integrated_mse"] <= old["integrated_mse"]+ld.GRID_TOL,
        fixed_reference_check_passed=fixed_check and incumbent["validated"] and all(
            incumbent["integrated_mse"] <= r["integrated_mse"]+ld.GRID_TOL for r in references),
    )
    return incumbent, rows, curves, reports, check, references


def run(registry, audit, stage6a, mode, budget):
    targets = {t.name: t for t in development_targets()}
    historical = {config(r): r for r in audit}
    timing = mode == "timing"
    updated = {k: row | {"updated_classification": historical[k]["recovered_classification"]}
               for k, row in registry.items()}
    tables = dict(reliability_audit=audit, prior_validated_incumbents=list(registry.values()),
                  targeted_restarts=[], restart_curves=[], bank_gains=[],
                  stationarity_checks=[], interval_extension=[], same_cap_n16_references=[])
    stationarity_cases = {(k[0], k[2]) for k, row in historical.items()
                          if row["incumbent_stationarity_unresolved"] or
                          row["recovered_classification"] == "stationarity_unresolved"}
    pairs = set(PRIORITY) | stationarity_cases
    if timing:
        present = {(name, count) for name, count in pairs if all((name, b, count) in registry for b in BETAS)}
        # Sample one stationarity-only setting in addition to all available priorities.
        pairs = present.intersection(PRIORITY) | set(sorted(present-set(PRIORITY))[:1])
    extensions = []
    if mode != "audit":
        for (name, count), beta in product(sorted(pairs), BETAS):
            key = (name, beta, count)
            saved = registry[key]
            incumbent, rows, curves, banks_, stationarity = compare_existing(
                targets[name], beta, count, saved, timing, budget)
            issues = any(not r["validated"] or r["invalid_inner_evaluations"] for r in rows)
            updated[key] = incumbent | dict(
                updated_classification=classification(
                    incumbent, issues, [change(saved, incumbent)], any(r["termination"] == "budget" for r in rows)),
                mse_gain_since_recovery=change(saved, incumbent), previous_incumbent_id=saved["candidate_id"],
                search_completed=True, search_numerical_issues=issues,
            )
            tables["targeted_restarts"].extend(rows)
            tables["restart_curves"].extend(curves)
            tables["bank_gains"].extend(banks_)
            tables["stationarity_checks"].append(stationarity)
            print(f"{name} N={count} beta={beta}: {len(rows)} attempts, "
                  f"MSE gain {change(saved, incumbent):.6g}, {updated[key]['updated_classification']}", flush=True)
        for name, beta in product(INTERVALS, BETAS):
            old = registry.get((name, beta, 8))
            proxy = old is None and timing
            if proxy:
                source = registry.get((name, beta, 4))
                if source is None:
                    continue
                p, coef = embed(source, 8)
                old = evaluate_fit(targets[name], beta, ld.fit_geometry(targets[name], p, beta, coefficients=coef),
                                   "timing_proxy", "n4_embedded_to_n8", "supplied")
            incumbent, rows, curves, banks_, check, refs = extend_interval(
                targets[name], beta, old, stage6a, timing, budget)
            issues = any(not r["validated"] or r["invalid_inner_evaluations"] for r in rows)
            check.update(timing_proxy=proxy, search_numerical_issues=issues)
            if not proxy:
                updated[name, beta, 16] = incumbent | dict(
                    updated_classification=classification(
                        incumbent, issues, [r["bank_gain"] for r in banks_],
                        any(r["termination"] == "budget" for r in rows)),
                    mse_gain_since_recovery=None, search_completed=True, search_numerical_issues=issues)
            extensions.append(check)
            tables["targeted_restarts"].extend(rows)
            tables["restart_curves"].extend(curves)
            tables["bank_gains"].extend(banks_)
            tables["same_cap_n16_references"].extend(refs)
            print(f"{name} N=16 beta={beta}: monotonic={check['monotonicity_passed']}, "
                  f"fixed={check['fixed_reference_check_passed']}, timing_proxy={proxy}", flush=True)
    tables["interval_extension"] = extensions
    # Recheck nesting in the whole registry; an improved lower budget does
    # not imply the saved upper-budget pool still contains that solution.
    # Where needed, score the exact embedding without an optimization rerun.
    repairs = []
    for name, beta in sorted({(n, b) for n, b, _ in updated}):
        previous = None
        for count in (1, 2, 4, 8, 16):
            key = (name, beta, count)
            if key not in updated:
                continue
            current = updated[key]
            if previous and current["integrated_mse"] > previous["integrated_mse"]+ld.GRID_TOL:
                p, coef = embed(previous, count)
                check = verify_embedding(targets[name], beta, previous, p, coef)
                row = evaluate_fit(targets[name], beta, ld.fit_geometry(targets[name], p, beta, coefficients=coef),
                                   "registry_embedding", f"carry_n{previous['n_primitives']}", "supplied")
                repairs.append(dict(**row, **check, prior_registry_mse=current["integrated_mse"],
                                    source_incumbent_id=previous["candidate_id"]))
                if check["embedding_passed"] and row["validated"]:
                    current = row | dict(updated_classification="stationarity_unresolved",
                                         previous_incumbent_id=current["candidate_id"],
                                         search_completed=current.get("search_completed", False),
                                         search_numerical_issues=current.get("search_numerical_issues", False))
            updated[key] = current | dict(
                monotonicity_passed=(previous is None or
                                     current["integrated_mse"] <= previous["integrated_mse"]+ld.GRID_TOL))
            previous = current
    tables["registry_embedding_repairs"] = repairs
    tables["validated_incumbents"] = list(updated.values())
    return tables


def summarize(tables, elapsed, mode, budget):
    rows, checks = tables["targeted_restarts"], tables["stationarity_checks"]
    intervals, incumbents = tables["interval_extension"], tables["validated_incumbents"]
    references = tables["same_cap_n16_references"]
    registry_ok = all(r["validated"] and r["monotonicity_passed"] for r in incumbents)
    extension_ok = all(r["embedding_passed"] and r["monotonicity_passed"] and
                       r["fixed_reference_check_passed"] for r in intervals)
    invalid = sum(r["invalid_inner_evaluations"] for r in rows)
    validation_failed = sum(not r["validated"] for r in rows)
    timing = []
    for count in sorted({r["n_primitives"] for r in rows}):
        group = [r for r in rows if r["n_primitives"] == count]
        timing.append(dict(n_primitives=count, attempts=len(group),
                           evaluations=sum(r["evaluations"] for r in group),
                           seconds=sum(r["wall_seconds"] for r in group)))
    summary = dict(
        mode=mode, elapsed_seconds=elapsed, fitting_budget=budget, grid_tolerance=ld.GRID_TOL,
        practical_margin=MARGIN, empirical_stability_threshold=STABILITY_MARGIN,
        provenance_original_cases=len(tables["reliability_audit"]),
        recovered_classifications=dict(Counter(r["recovered_classification"] for r in tables["reliability_audit"])),
        updated_classifications=dict(Counter(r["updated_classification"] for r in incumbents)),
        optimization_attempts=len(rows), objective_evaluations=sum(r["evaluations"] for r in rows),
        coefficient_solver_calls=sum(r["coefficient_solver_calls"] for r in rows+references),
        invalid_inner_evaluations=invalid, invalid_returned_candidates=validation_failed,
        timing_by_primitive_budget=timing, incumbent_registry_count=len(incumbents),
        stationarity_checks=len(checks), stationarity_improved=sum(r["stationarity_improved"] for r in checks),
        stationary_after_polish=sum(r["full_first_order_check_passed"] for r in checks),
        stationarity_practical_mse_gain=sum(r["polished_mse_gain"] is not None and
                                           r["polished_mse_gain"] >= MARGIN for r in checks),
        interval_extension_cases=len(intervals), interval_timing_proxies=sum(r["timing_proxy"] for r in intervals),
        registry_embedding_repairs=len(tables["registry_embedding_repairs"]),
        registry_monotonic=registry_ok, interval_checks_passed=extension_ok,
        maximum_selected_refined_grid_envelope=max(r["refined_grid_envelope"] for r in incumbents),
        passed=registry_ok and extension_ok and not validation_failed and not invalid,
    )
    if mode == "timing":
        rates = {r["n_primitives"]: r["seconds"]/r["evaluations"] for r in timing if r["evaluations"]}
        # Evaluate caps, not a prediction that each solve consumes the cap.
        case_caps = {2: 3*83*BUDGET, 4: 3*83*BUDGET, 16: 6*17*BUDGET}
        summary["priority_and_extension_evaluation_ceiling"] = sum(case_caps.values())
        summary["cap_extrapolation_seconds_by_measured_budget"] = {
            str(n): case_caps[n]*rate for n, rate in rates.items() if n in case_caps}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("audit", "timing", "targeted"), required=True)
    for name in ("pilot", "recovery", "stage6a", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--timing-evaluations", type=int, default=120)
    args = parser.parse_args()
    if not 2 <= args.timing_evaluations <= BUDGET:
        parser.error("--timing-evaluations must be between 2 and 2000")
    registry, audit = read_registry(args.pilot, args.recovery, full=args.mode == "targeted")
    stage6a = stage6a_inputs(args.stage6a)
    fixed = {(r["target"], r["beta"], r["n_primitives"], r["width_ratio"]): r["integrated_mse"]
             for r in stage6a["pilot_fits"]}
    args.output.mkdir(parents=True, exist_ok=False)
    budget = args.timing_evaluations if args.mode == "timing" else BUDGET
    start = perf_counter()
    tables = run(registry, audit, fixed, args.mode, budget)
    summary = summarize(tables, perf_counter()-start, args.mode, budget)
    summary["inputs"] = {key: metadata(getattr(args, key)) for key in ("pilot", "recovery", "stage6a")}
    write(args.output, tables, summary, stem="stage6b2b_summary")
    print(f"Registry {summary['incumbent_registry_count']} | starts {summary['optimization_attempts']} | "
          f"evaluations {summary['objective_evaluations']} | N=16 checks {summary['interval_extension_cases']} | "
          f"{summary['elapsed_seconds']:.1f}s | gate {'PASS' if summary['passed'] else 'FAIL'}")
    print(json.dumps(summary["updated_classifications"], sort_keys=True))
    print(f"Report {args.output/'stage6b2b_summary.json'}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
