"""Numerical and optimization reliability study for nested 1D dictionaries."""

import argparse
import hashlib
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import learned as ld
from .audit_stage6b_optimization import audit, reliability
from .numerics import BETAS
from .run_stage6b import BUDGETS, MARGIN, NAMES, STABILITY_MARGIN, stage6a_inputs, write
from .targets import development_targets
from .verify_stage6b import dense_search

THIN = "interval/half_width_0.03125"
TEXTURE = "texture/cycles_8"
SHARP = "step/sharp"
FAST_TEXTURE = "texture/cycles_16"
INDEPENDENT = {(SHARP, 2), (TEXTURE, 2), (THIN, 4), (FAST_TEXTURE, 4)}
EXTENDED = INDEPENDENT | {(TEXTURE, 8)}
TIMING = {TEXTURE: 8, THIN: 4, SHARP: 2}
EMBED_TOL = 1e-12


@dataclass(frozen=True)
class Settings:
    starts: int = 16
    evaluations: int = 1000
    extended_evaluations: int = 2000
    additional_starts: int = 8


def geometry_of(row):
    return ld.pack(row["centers"], row["half_widths"])


def embed(row, count):
    """Deterministic largest-gap placement with initially inactive atoms."""
    centers = list(row["centers"])
    widths = list(row["half_widths"])
    if count <= len(centers):
        raise ValueError("Embedding requires additional atom slots")
    for _ in range(count-len(centers)):
        edges = np.sort(np.r_[-1., centers, 1.])
        gaps = np.diff(edges)
        i = int(np.argmax(gaps))
        centers.append(float((edges[i]+edges[i+1])/2))
        widths.append(float(np.clip(gaps[i]/2, ld.MIN_WIDTH, ld.MAX_WIDTH)))
    return ld.pack(centers, widths), np.r_[row["coefficients"], np.zeros(count+1-len(row["coefficients"]))]


def verify_embedding(target, beta, earlier, point, coefficients):
    old_point = geometry_of(earlier)
    x, weights = ld.fitting_quadrature(target, point)
    # Also check a grid independent of both representations' divisions.
    probe = np.r_[x, np.linspace(-1, 1, 4097)]
    old = ld.basis(probe, old_point, beta) @ earlier["coefficients"]
    new = ld.basis(probe, point, beta) @ coefficients
    split = len(x)
    truth = target.evaluate(x)
    old_loss = float(weights @ (old[:split]-truth)**2 / 2)
    new_loss = float(weights @ (new[:split]-truth)**2 / 2)
    difference = float(np.max(np.abs(old-new)))
    return dict(max_prediction_difference=difference, shared_grid_mse_difference=new_loss-old_loss,
                embedding_passed=difference <= EMBED_TOL and abs(new_loss-old_loss) <= EMBED_TOL)


def attempt(target, beta, label, point, budget, method="reduced"):
    run = ld.optimize(target, beta, point, budget, joint=method == "joint", gradient_free=method == "powell")
    centers, widths = ld.unpack(point)
    return dict(source=label, method=method, start_centers=centers.tolist(), start_half_widths=widths.tolist(),
                **{k: v for k, v in run.items() if k not in ("best", "initial")},
                initial_training_mse=run["initial"]["loss"], initial_fit=run["initial"],
                **(ld.assess(target, beta, run["best"]) if run["best"] is not None else {}))


def supplied(target, beta, label, point, coefficients):
    fit = ld.fit_geometry(target, point, beta, coefficients=coefficients)
    return dict(source=label, method="feasible_incumbent", evaluations=0, coefficient_solver_calls=0,
                invalid_inner_evaluations=0, termination="supplied", seconds=0.,
                **ld.assess(target, beta, fit))


def choose(rows, validated=True):
    eligible = [r for r in rows if r.get("feasible") and (not validated or not r["grid_sensitive"])]
    return min(eligible, key=lambda r: r["integrated_mse"], default=None)


def estimate_gain(reference, challenger):
    return reference["integrated_mse"]-challenger["integrated_mse"] if reference and challenger else None


def run_case(target, beta, count, previous, historical, settings, diagnostics=True):
    began = perf_counter()
    bank, width_audit = ld.starts(count, size=settings.starts)
    stages = {}
    fixed = []
    stages["paired"] = [attempt(target, beta, label, x, settings.evaluations) for label, x in bank]
    for row, (label, _) in zip(stages["paired"], bank):
        initial = row.pop("initial_fit")
        if label.startswith("lattice_"):
            fixed.append(dict(width_ratio=float(label.split("_")[1]), **ld.assess(target, beta, initial)))
    embedding = None
    if previous:
        point, coef = embed(previous, count)
        embedding = verify_embedding(target, beta, previous, point, coef)
        raw = supplied(target, beta, "nested_embedding", point, coef)
        embedding.update(model_mse_difference=raw["integrated_mse"]-previous["integrated_mse"])
        nested = attempt(target, beta, "nested_refit", point, settings.evaluations)
        nested.pop("initial_fit")
        stages["nested"] = [raw, nested]
    if historical:
        prior = supplied(target, beta, "stage6b1", geometry_of(historical), historical["coefficients"])
        prior["historical_optimization_limited"] = historical["optimization_limited"]
        prior["replayed_mse_difference"] = prior["integrated_mse"]-historical["integrated_mse"]
        if prior["feasible"] and abs(prior["replayed_mse_difference"]) <= ld.GRID_TOL:
            stages["historical"] = [prior]
        else:
            stages["historical_incompatible"] = [prior | {"feasible": False}]
    if diagnostics:
        if (target.name, count) in EXTENDED:
            extra, _ = ld.starts(count, seed=1607, random_only=settings.additional_starts)
            stages["additional_starts"] = [attempt(target, beta, label, x, settings.evaluations)
                                          for label, x in extra]
            stages["extended_budget"] = [attempt(target, beta, label, x, settings.extended_evaluations)
                                         for label, x in bank]
        if (target.name, count) in INDEPENDENT:
            # Preserve the starts implicated in the original N=2 diagnostic.
            diagnostic_bank = [p for p in bank if p[0] == "lattice_1" or
                               p[0] == next(label for label, _ in bank if label.startswith("random_"))]
            stages["independent"] = [
                attempt(target, beta, label, x, settings.extended_evaluations, method)
                for (label, x), method in product(diagnostic_bank, ("joint", "powell"))
            ]
    restarts, curves = [], []
    for protocol, rows in stages.items():
        current = None
        for i, row in enumerate(rows, start=1):
            row.pop("initial_fit", None)
            row["protocol"] = protocol
            if row.get("feasible") and not row["grid_sensitive"]:
                current = choose([r for r in (current, row) if r is not None])
            curves.append(dict(protocol=protocol, attempt_index=i, start=row["source"],
                               best_integrated_mse=current["integrated_mse"] if current else None))
        restarts.extend(rows)
    paired = choose(stages["paired"])
    best = choose(restarts)
    raw_best = choose(restarts, validated=False)
    if best is None or paired is None:
        raise RuntimeError(f"No grid-validated estimates for {target.name}, N={count}, beta={beta}")
    gains = {}
    for name in ("additional_starts", "extended_budget", "nested", "independent"):
        candidate = choose(stages.get(name, []))
        gains[name] = estimate_gain(paired, candidate)
    monotonic = estimate_gain(previous, best)
    bad_inner = sum(row["invalid_inner_evaluations"] for row in restarts)
    limited = reliability(paired | {"invalid_inner_evaluations": bad_inner},
                          (max(0., g) if g is not None else None for g in gains.values()))
    signed = []
    extended = {r["source"]: r for r in stages.get("extended_budget", [])}
    for direct in stages.get("independent", []):
        baseline = extended[direct["source"]]
        signed.append(dict(start=direct["source"], method=direct["method"],
                           solver_minus_same_start_reduced_mse=estimate_gain(direct, baseline)
                           if "integrated_mse" in direct and "integrated_mse" in baseline else None,
                           grid_sensitive=direct.get("grid_sensitive", True) or baseline.get("grid_sensitive", True)))
    key = dict(target=target.name, beta=beta, n_primitives=count)
    case = dict(
        **key, best=best, best_unfiltered_source=raw_best["source"],
        best_unfiltered_protocol=raw_best["protocol"], best_unfiltered_grid_sensitive=raw_best["grid_sensitive"],
        paired_best=paired, numerical_validation_passed=not raw_best["grid_sensitive"] and not bad_inner,
        primary_optimization_limited=(paired["termination"] != "converged" or
                                      paired["projected_gradient"] > ld.OUTER_TOL),
        empirical_classification=limited, gains_vs_paired=gains,
        independent_observed_better_fit=bool(gains["independent"] is not None and gains["independent"] > 0),
        previous_budget_mse_reduction=monotonic, monotonicity_passed=monotonic is None or monotonic >= -ld.GRID_TOL,
        embedding=embedding, seconds=perf_counter()-began, invalid_inner_evaluations=bad_inner,
        fixed_reference_check_passed=all(r["inner_valid"] and not r["grid_sensitive"] and
                                         r["integrated_mse"] >= best["integrated_mse"]-ld.GRID_TOL for r in fixed),
    )
    return case, dict(
        restarts=[key | row for row in restarts], best_objective_curves=[key | row for row in curves],
        independent_solver_gaps=[key | row for row in signed],
        same_cap_fixed_fits=[key | row for row in fixed],
        lattice_width_audit=[key | row for row in width_audit],
    )


def run_searches(targets, settings, primary=None):
    rows = []
    for name, beta in product(NAMES, BETAS):
        start = perf_counter()
        target = targets[name]
        coarse, count, discrete = dense_search(target, beta)
        point = geometry_of(discrete)
        refined = [attempt(target, beta, "discrete_grid", point, settings.evaluations, method)
                   for method in ("reduced", "powell")]
        for row in refined:
            row.pop("initial_fit")
        candidates = [dict(source="discrete", **discrete), *refined]
        best = choose(candidates)
        raw_best = choose(candidates, validated=False)
        original = primary.get((name, beta)) if primary else None
        rows.append(dict(target=name, beta=beta, n_primitives=1, coarse_mse=coarse, discrete_count=count,
                         discrete=candidates[0], refinements=refined, selected=best["source"]
                         if best["source"] == "discrete" else best["method"], best=best,
                         reduced_minus_powell_mse=estimate_gain(refined[0], refined[1]),
                         primary_minus_search_mse=estimate_gain(original, best),
                         objective_evaluations=count+1+sum(r["evaluations"] for r in refined),
                         coefficient_solver_calls=discrete["search_coefficient_solver_calls"]+
                         sum(r["coefficient_solver_calls"] for r in refined),
                         numerical_validation_passed=not raw_best["grid_sensitive"] and
                         not any(r["invalid_inner_evaluations"] for r in refined),
                         seconds=perf_counter()-start))
        print(f"N=1 search: {name} beta={beta}", flush=True)
    return rows


def metadata(input_path):
    return dict(path=str(input_path), sha256=hashlib.sha256(input_path.read_bytes()).hexdigest())


def execute(args):
    settings = Settings(args.starts, args.evaluations, args.extended_evaluations, args.additional_starts)
    stage6a = stage6a_inputs(args.stage6a)
    fixed_lookup = {(r["target"], r["n_primitives"], r["beta"], r["width_ratio"]): r["integrated_mse"]
                    for r in stage6a["pilot_fits"]}
    prior = json.loads(args.historical.read_text(encoding="utf-8"))
    ancestry = prior["summary"]
    if not (ancestry["passed_numerical_checks"] and ancestry["best_primary_fits"] == 96 and
            ancestry["fitting_gauss_order"] == ld.FITTING_ORDER and
            ancestry["fitting_max_panel"] == ld.FITTING_MAX_PANEL and ancestry["coefficient_cap"] == ld.CAP):
        raise ValueError("Expected the corrected, numerically validated Stage 6B.1 full pilot")
    verification = json.loads(args.verification.read_text(encoding="utf-8"))
    tables = audit(prior, verification)
    old = {(r["target"], r["beta"], r["n_primitives"]): r for r in prior["best_fits"] if r["protocol"] == "primary"}
    targets = {t.name: t for t in development_targets()}
    cases = []
    start = perf_counter()
    if args.mode in ("timing", "pilot"):
        plan = TIMING if args.mode == "timing" else dict.fromkeys(NAMES, 8)
        searches = {(r["target"], r["beta"]): r["best"] for r in args.search_results} if args.search_results else {}
        for (name, maximum), beta in product(plan.items(), BETAS):
            previous = None
            for count in (n for n in BUDGETS if n <= maximum):
                case, new_tables = run_case(targets[name], beta, count, previous,
                                            old[name, beta, count], settings)
                cases.append(case)
                for label, rows in new_tables.items():
                    tables.setdefault(label, []).extend(rows)
                previous = case["best"]
                if count == 1 and (name, beta) in searches:
                    # Search results participate before embedding into N=2.
                    independent = supplied(targets[name], beta, "n1_independent_search",
                                           geometry_of(searches[name, beta]), searches[name, beta]["coefficients"])
                    independent["protocol"] = "n1_search"
                    tables["restarts"].append(dict(target=name, beta=beta, n_primitives=1, **independent))
                    gap = estimate_gain(previous, independent)
                    case["gains_vs_paired"]["n1_search"] = estimate_gain(case["paired_best"], independent)
                    previous = choose([previous, independent])
                    case["best"] = previous
                    case["numerical_validation_passed"] &= independent["feasible"] and not independent["grid_sensitive"]
                    if gap >= STABILITY_MARGIN:
                        case["empirical_classification"] = reliability(
                            case["paired_best"],
                            (max(0., g) if g is not None else None for g in case["gains_vs_paired"].values()))
                print(f"{name} beta={beta} N={count} {case['seconds']:.2f}s", flush=True)
        tables["best_fits"] = [dict(
            **{k: v for k, v in c.items() if k not in ("best", "paired_best")}, selected=c["best"],
            paired=c["paired_best"]) for c in cases]
        case_lookup = {(c["target"], c["beta"], c["n_primitives"]): c for c in cases}
        capped_lookup = {(r["target"], r["beta"], r["n_primitives"], r["width_ratio"]): r["integrated_mse"]
                         for r in tables["same_cap_fixed_fits"]}
        tables["fixed_vs_learned"] = [
            dict(target=r["target"], beta=r["beta"], n_primitives=r["n_primitives"], width_ratio=r["width_ratio"],
                 admissible=r["admissible"],
                 stage6a_unbounded_mse=fixed_lookup[prior_key + (r["width_ratio"],)],
                 same_cap_fixed_mse=capped_lookup.get(key + (r["width_ratio"],)),
                 learned_mse=case_lookup[key]["best"]["integrated_mse"])
            for r in tables["lattice_width_audit"]
            for key in [(r["target"], r["beta"], r["n_primitives"])]
            for prior_key in [(r["target"], r["n_primitives"], r["beta"])]
        ]
    if args.mode == "search":
        tables["n1_independent_search"] = run_searches(targets, settings)
    elapsed = perf_counter()-start
    summary = dict(mode=args.mode, elapsed_seconds=elapsed, settings=asdict(settings),
                   stage6a=metadata(args.stage6a), historical=metadata(args.historical),
                   verification=metadata(args.verification), search_input=metadata(args.search) if args.search else None,
                   practical_margin=MARGIN,
                   empirical_stability_threshold=STABILITY_MARGIN, grid_tolerance=ld.GRID_TOL,
                   cases=len(cases), objective_evaluations=sum(r["evaluations"] for r in tables.get("restarts", [])) +
                   sum(r["objective_evaluations"] for r in tables.get("n1_independent_search", [])),
                   coefficient_solver_calls=sum(r["coefficient_solver_calls"] for r in tables.get("restarts", [])) +
                   sum(r["coefficient_solver_calls"] for r in tables.get("n1_independent_search", [])),
                   reliability_counts=dict(Counter(c["empirical_classification"] for c in cases)),
                   passed=all(c["numerical_validation_passed"] and c["monotonicity_passed"] and
                              c["fixed_reference_check_passed"] and
                              (not c["embedding"] or c["embedding"]["embedding_passed"] and
                               abs(c["embedding"]["model_mse_difference"]) <= ld.GRID_TOL) for c in cases) and
                   all(r["numerical_validation_passed"] for r in tables.get("n1_independent_search", [])))
    if args.mode == "timing":
        primary_seconds = {n: np.mean([sum(r["seconds"] for r in tables["restarts"]
                                         if r["target"] == c["target"] and r["beta"] == c["beta"] and
                                         r["n_primitives"] == n and r["protocol"] in ("paired", "nested"))
                                       for c in cases if c["n_primitives"] == n]) for n in BUDGETS}
        extras = sum(r["seconds"] for r in tables["restarts"]
                     if r["protocol"] in ("additional_starts", "extended_budget", "independent"))
        unmeasured = len(EXTENDED - {(c["target"], c["n_primitives"]) for c in cases})
        measured = len(EXTENDED) - unmeasured
        summary["full_pilot_rough_seconds_excluding_n1_search"] = float(
            (len(NAMES)*len(BETAS)*sum(primary_seconds.values()) + extras*len(EXTENDED)/measured)
            * (elapsed/sum(r["seconds"] for r in tables["restarts"])))
    return tables, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("audit", "timing", "search", "pilot"), required=True)
    for option in ("output", "stage6a", "historical", "verification"):
        parser.add_argument("--"+option, type=Path, required=True)
    parser.add_argument("--search", type=Path, help="Saved Stage 6B.2 search report, required for the full pilot")
    for k, value in asdict(Settings()).items():
        parser.add_argument("--"+k.replace("_", "-"), type=int, default=value)
    args = parser.parse_args()
    if args.starts < 4 or args.additional_starts < 1 or not 2 <= args.evaluations <= args.extended_evaluations:
        parser.error("Require >=4 starts, >=1 additional start, and 2 <= evaluations <= extended evaluations")
    if args.mode == "pilot" and args.search is None:
        parser.error("--mode pilot requires the reviewed --search report")
    if args.search:
        search = json.loads(args.search.read_text(encoding="utf-8"))
        if not search["summary"]["passed"]:
            parser.error("The search report must pass numerical validation")
        args.search_results = search["n1_independent_search"]
    else:
        args.search_results = []
    if args.search and (len(args.search_results) != len(NAMES)*len(BETAS) or
                        {(r["target"], r["beta"]) for r in args.search_results} != set(product(NAMES, BETAS))):
        parser.error("The search report must contain all eight targets and all three betas")
    args.output.mkdir(parents=True, exist_ok=False)
    tables, summary = execute(args)
    write(args.output, tables, summary, stem="stage6b2_summary")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
