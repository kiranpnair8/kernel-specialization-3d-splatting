"""Incremental, CPU-only Stage 6C.2 learned-geometry pilot runner."""

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import platform
from time import perf_counter
import tracemalloc

import numpy as np
import scipy
from scipy.optimize import lsq_linear

from . import learned2d as ld
from . import spatial2d as model
from .learned import CAP, KKT_TOL, MIN_WIDTH, OUTER_TOL
from .numerics import BETAS
from .quadrature2d import INTEGRATION_TOL, PRACTICAL_MARGIN, build_grid
from .run_stage6b import STABILITY_MARGIN, write
from .run_stage6b2 import metadata
from .run_stage6c1 import symmetry_checks
from .targets2d import Target2D, realize

BUDGETS = (2, 4, 8)
TIMING = (("sharp", 2), ("texture_8", 4), ("thin_strip", 8))
SMOKE = (("sharp", 2), ("sharp", 4), ("texture_8", 2))
INDEPENDENT = set(TIMING)


def battery():
    targets = {"sharp": realize("sharp", 0, orientation=.57), "smooth": realize("smooth", 0, orientation=.57)}
    targets.update({f"texture_{n}": realize("texture", 2, orientation=1.12, frequency=float(n)) for n in (2, 8, 16)})
    targets.update(
        thin_strip=realize("strip", 3, orientation=.24, structure_width=1/16),
        wide_strip=realize("strip", 3, orientation=.24, structure_width=1/4),
        curved_strip=realize("curved", 4, orientation=.68, structure_width=1/16, curvature=.6),
        quadratic=realize("polynomial", 6),
    )
    return targets


def fitting_grid(target, order=8):
    # A single target-only partition across all current and trial geometries.
    return build_grid(target, order=order, max_panel=1/16)


def verify():
    directions = []
    target = battery()["texture_16"]
    grid = fitting_grid(target, order=5)
    for beta in BETAS:
        for case, point in (
            ("narrow_boundary", ld.pack([[.976, -.95], [-.25, .12]], [MIN_WIDTH*1.06, .078])),
            ("active_coefficients", ld.pack([[.01, .08], [.013, .08]], [.18, .18])),
        ):
            current_target = target
            if case == "active_coefficients":
                class SignedDifference:
                    def evaluate(self, points):
                        return model.basis(points, [[.01, .08], [.013, .08]], [.18, .18], beta) @ [.5, -3., 3.]
                current_target = SignedDifference()
            reduced = ld.Reduced(current_target, grid, beta)
            initial = reduced.evaluate(point)
            direction = np.random.default_rng(62071).normal(size=len(point))
            direction /= np.linalg.norm(direction)

            def finite_difference_input(probe):
                centers, widths = ld.unpack(probe)
                a = model.basis(grid.points, centers, widths, beta)*reduced.scale[:, None]
                # Independent bounded solver for the finite-difference scalar.
                result = lsq_linear(a, reduced.response, bounds=(-CAP, CAP), method="trf", tol=1e-13)
                residual = a @ result.x-reduced.response
                return float(residual @ residual), np.isclose(np.abs(result.x), CAP, atol=1e-7, rtol=0)

            for i, vector in enumerate([*np.eye(len(point)), direction]):
                step = 1e-6
                lo, active_lo = finite_difference_input(point-step*vector)
                hi, active_hi = finite_difference_input(point+step*vector)
                numeric = (hi-lo)/(2*step)
                analytical = float(initial["gradient"] @ vector)
                active = np.isclose(np.abs(initial["coefficients"]), CAP, atol=1e-7, rtol=0)
                same = np.array_equal(active_lo, active) and np.array_equal(active_hi, active)
                err = abs(numeric-analytical)
                directions.append(dict(
                    beta=beta, fixture=case, direction=i, analytical=analytical, numeric=numeric,
                    absolute_error=err, same_active_set=same, active_coefficients=int(active.sum()),
                    inner_kkt=initial["inner_kkt"], passed=bool(
                        same and initial["inner_valid"] and err <= 2e-7+5e-5*abs(analytical) and
                        (case != "active_coefficients" or active.any())),
                ))
    return {"reduced_gradient_checks": directions, "cusp_checks": symmetry_checks()}


def resource_probe(target, beta, point):
    rows = []
    for order in (6, 8):
        started = perf_counter()
        grid = fitting_grid(target, order)
        build_seconds = perf_counter()-started
        reduced = ld.Reduced(target, grid, beta)
        reduced.evaluate(point)
        samples = []
        for _ in range(3):
            begin = perf_counter()
            fit = reduced.evaluate(point)
            samples.append(perf_counter()-begin)
        tracemalloc.start()
        try:
            reduced.evaluate(point)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        rows.append(dict(order=order, nodes=len(grid.points), grid_storage_bytes=grid.points.nbytes+grid.weights.nbytes,
                         grid_build_seconds=build_seconds, traced_peak_bytes=peak,
                         call_seconds=float(np.median(samples)), fitting_mse=fit["loss"]))
    return rows


def select(candidates):
    valid = [r for r in candidates if r.get("numerical_valid", False)]
    return min(valid, key=lambda r: r["independent_gauss_mse"], default=None)


def run_case(name, target, beta, n, grid, previous, mode, budget):
    began = perf_counter()
    reduced = ld.Reduced(target, grid, beta)
    key = dict(target=name, beta=beta, n_primitives=n)
    rows, fixed, nested, resource, curve = [], [], [], [], []
    bank = ld.starts(n)
    if mode == "timing":
        resource = [key | r for r in resource_probe(target, beta, bank[0][2])]
        bank = bank[:1]
    elif mode == "smoke":
        bank = [bank[0], bank[2]]

    def attempt(label, seed, point, protocol, method):
        best, first, ledger = ld.optimize(reduced, point, budget, method)
        centers, widths = ld.unpack(point)
        result = key | dict(label=label, seed=seed, protocol=protocol, method=method,
                            start_centers=centers.tolist(), start_half_widths=widths.tolist(),
                            numerical_valid=False, **ledger)
        if best is not None:
            result.update(ld.assess_fit(target, grid, beta, best))
        if protocol == "paired" and label.startswith("lattice") and first is not None:
            fixed.append(key | dict(label=label, protocol="fixed_reference", seed=seed) |
                         ld.assess_fit(target, grid, beta, first))
        rows.append(result)
        current = select(rows+fixed)
        curve.append(key | dict(restart_index=len(rows), protocol=protocol, label=label,
                                 best_validated_mse=current["independent_gauss_mse"] if current else None))
        print(f"  {name} N={n} beta={beta} {protocol}/{label}: "
              f"{ledger['evaluations']} evals, validated={result['numerical_valid']}", flush=True)

    for label, seed, point in bank:
        attempt(label, seed, point, "paired", "reduced")
    if previous:
        point, coef = ld.embed(previous, n)
        raw, check = ld.verify_embedding(target, grid, beta, previous, point, coef)
        nested.append(key | check)
        rows.append(key | dict(label="zero_amplitude_embedding", seed=None, protocol="nested_exact", method="supplied",
                               evaluations=0, diagnostic_evaluations=0, coefficient_solver_calls=0,
                               invalid_inner_evaluations=0, optimizer_seconds=0., termination="supplied",
                               **raw))
        attempt("embedded_refit", None, point, "nested_refit", "reduced")
    if mode != "timing" and (name, n) in INDEPENDENT:
        label, seed, point = bank[0]
        attempt(label, seed, point, "same_start_independent", "powell")

    ordinary = select([r for r in rows if r["protocol"] == "paired"])
    direct = select([r for r in rows if r["protocol"] == "same_start_independent"])
    raw_candidates = rows+fixed
    selected = select(raw_candidates)
    plausible = selected["independent_gauss_mse"] if selected else float("inf")
    flagged = [r for r in rows if not r["numerical_valid"] and (
        "fitting_mse" not in r or min(r["fitting_mse"], r["independent_gauss_mse"]) < plausible+INTEGRATION_TOL)]
    coverage = ordinary is not None and direct is not None
    last_bank_gain = None
    paired_valid = [r for r in rows if r["protocol"] == "paired" and r["numerical_valid"]]
    if len(paired_valid) >= 4:
        prefix = min(r["independent_gauss_mse"] for r in paired_valid[:len(paired_valid)//2])
        last_bank_gain = prefix-ordinary["independent_gauss_mse"]
    independent_gap = None
    matched = next((r for r in rows if direct and r["protocol"] == "paired" and
                    r["label"] == direct["label"] and r["numerical_valid"]), None)
    if matched is not None:
        independent_gap = direct["independent_gauss_mse"]-matched["independent_gauss_mse"]
    monotonic = bool(selected and (not previous or
                                   plausible <= previous["independent_gauss_mse"]+INTEGRATION_TOL))
    fixed_ok = bool(selected and len(fixed) == sum(label.startswith("lattice") for label, _, _ in bank) and
                    all(r["numerical_valid"] and r["inner_valid"] and
                        plausible <= r["independent_gauss_mse"]+INTEGRATION_TOL for r in fixed))
    issues = sum(r["invalid_inner_evaluations"] for r in rows)
    numerical = bool(selected and not flagged and not issues and fixed_ok and monotonic and
                     all(r["passed"] for r in nested))
    if not numerical:
        status = "numerically_unresolved"
    elif any(x is not None and abs(x) > STABILITY_MARGIN for x in (last_bank_gain, independent_gap)):
        status = "optimization_sensitive"
    elif selected["projected_gradient"] is None or selected["projected_gradient"] > OUTER_TOL or selected["inner_kkt"] > KKT_TOL:
        status = "stationarity_unresolved"
    elif not coverage or last_bank_gain is None:
        status = "insufficiently_checked"
    else:
        status = "empirically_stable_on_checked_diagnostics"
    case = key | dict(
        selected=selected, optimisation_status=status, numerical_validation_passed=numerical,
        independent_minus_matched_mse=independent_gap, latter_half_restart_gain=last_bank_gain,
        first_to_best_ordinary_gain=(paired_valid[0]["independent_gauss_mse"]-
                                     ordinary["independent_gauss_mse"]) if ordinary else None,
        nested_or_diagnostic_gain=(ordinary["independent_gauss_mse"]-plausible) if ordinary and selected else None,
        monotonicity_passed=monotonic, fixed_reference_check_passed=fixed_ok,
        invalid_inner_evaluations=issues,
        budget_exhausted_attempts=sum(r["termination"] == "budget" for r in rows),
        candidate_labels_for_frozen_replay=[r["protocol"]+"/"+r["label"] for r in flagged],
        seconds=perf_counter()-began,
    )
    return dict(case=case, restarts=rows, fixed_references=fixed, nested_checks=nested,
                resource_benchmark=resource, restart_curves=curve)


def persist(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def run(args, provenance, approved_timing):
    targets = battery()
    pairs = {"timing": TIMING, "smoke": SMOKE, "pilot": tuple(product(targets, BUDGETS))}[args.mode]
    plan = sorted((name, beta, n) for (name, n), beta in product(pairs, BETAS))
    settings = dict(
        protocol_version=1, mode=args.mode, evaluations=args.evaluations, validation=provenance,
        timing_report=approved_timing, target_definitions={k: asdict(t) for k, t in targets.items()},
    )
    # Normalize tuples identically across fresh and resumed invocations.
    settings = json.loads(json.dumps(settings))
    manifest = args.output/"run_manifest.json"
    cases_dir = args.output/"cases"
    if args.resume:
        if json.loads(manifest.read_text(encoding="utf-8")) != settings:
            raise ValueError("Resume manifest differs from the requested experiment settings")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        cases_dir.mkdir()
        persist(manifest, settings)
    tables = dict(configurations=[], restarts=[], fixed_references=[], nested_checks=[],
                  resource_benchmark=[], restart_curves=[])
    current_name, grid, incumbents = None, None, {}
    for name, beta, n in plan:
        path = cases_dir/f"{name}_beta{beta}_n{n}.json"
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
        else:
            if name != current_name:
                current_name, grid = name, fitting_grid(targets[name])
            previous = incumbents.get((name, beta, n//2)) if args.mode != "timing" and n > 2 else None
            record = run_case(name, targets[name], beta, n, grid, previous, args.mode, args.evaluations)
            persist(path, record)
        case = record.pop("case")
        incumbents[name, beta, n] = case["selected"]
        if args.mode == "pilot" and n > 2 and not record["nested_checks"]:
            case["numerical_validation_passed"] = False
            case["monotonicity_passed"] = False
            case["optimisation_status"] = "missing_lower_budget_incumbent"
        tables["configurations"].append(case)
        for table, rows in record.items():
            tables[table].extend(rows)
        print(f"{name} N={n} beta={beta}: {case['optimisation_status']}, "
              f"{case['seconds']:.2f}s", flush=True)
    tables["target_definitions"] = [dict(target=name, **asdict(t)) for name, t in targets.items()]
    return tables


def summarize(tables, budget, mode, source, elapsed):
    cases, attempts = tables.get("configurations", []), tables.get("restarts", [])
    status = dict(
        mode=mode, elapsed_seconds=elapsed, python=platform.python_version(), numpy=np.__version__,
        scipy=scipy.__version__, objective_evaluation_ceiling=budget, stage6c1_validation=source,
        integration_tolerance=INTEGRATION_TOL, practical_margin=PRACTICAL_MARGIN,
        total_configurations=len(cases), validated_configurations=sum(r["numerical_validation_passed"] for r in cases),
        optimization_status=dict(Counter(r["optimisation_status"] for r in cases)),
        objective_evaluations=sum(r["evaluations"] for r in attempts),
        extra_diagnostic_evaluations=sum(r["diagnostic_evaluations"] for r in attempts),
        paired_attempts=sum(r["protocol"] == "paired" for r in attempts),
        nested_refits=sum(r["protocol"] == "nested_refit" for r in attempts),
        independent_attempts=sum(r["protocol"] == "same_start_independent" for r in attempts),
        flagged_for_frozen_replay=sum(len(r["candidate_labels_for_frozen_replay"]) for r in cases),
        passed=all(r["numerical_validation_passed"] for r in cases) and
        all(r["passed"] for k in ("reduced_gradient_checks", "cusp_checks") for r in tables.get(k, [])),
    )
    if cases:
        status["saved_case_seconds"] = sum(r["seconds"] for r in cases)
        status["maximum_validated_envelope"] = max((q["selected"]["revised_envelope"] for q in cases
                                                  if q["selected"]), default=None)
    if mode == "verify":
        checks = tables["reduced_gradient_checks"]
        status["reduced_derivative_checks"] = len(checks)
        status["active_bound_checks"] = sum(r["active_coefficients"] > 0 for r in checks)
        status["max_reduced_gradient_absolute_error"] = max(r["absolute_error"] for r in checks)
    if mode == "timing":
        timing = []
        for n in BUDGETS:
            group = [r for r in attempts if r["n_primitives"] == n]
            calls = sum(r["evaluations"] for r in group)
            seconds = sum(r["optimizer_seconds"] for r in group)
            assessments = sum(r["seconds"] for r in cases if r["n_primitives"] == n)-seconds
            scale = {2: 219, 4: 246, 8: 246}[n]
            timing.append(dict(n_primitives=n, measured_evaluations=calls, measured_optimizer_seconds=seconds,
                               measured_case_overhead_seconds=assessments,
                               projected_pilot_seconds=(scale*budget*seconds/calls + scale*assessments/len(group))
                               if calls else None))
        status["pilot_cap_extrapolation_by_budget"] = timing
        status["pilot_cap_extrapolation_seconds"] = sum(r["projected_pilot_seconds"] or 0 for r in timing)
    return status


def plot_reconstructions(tables, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    targets = battery()
    cases = tables["configurations"]
    x = np.linspace(-1, 1, 240)
    points = np.column_stack([a.ravel() for a in np.meshgrid(x, x)])
    examples = [(name, max(r["n_primitives"] for r in cases if r["target"] == name))
                for name in ("sharp", "texture_8", "thin_strip") if any(r["target"] == name for r in cases)]
    fig, axes = plt.subplots(len(examples), 7, figsize=(10.8, 1.85*len(examples)), squeeze=False, layout="constrained")
    for i, (name, n) in enumerate(examples):
        truth = targets[name].evaluate(points)
        axes[i, 0].imshow(truth.reshape(len(x), len(x)), origin="lower", vmin=0, vmax=1, cmap="gray")
        axes[i, 0].set_title(f"{name.replace('_',' ')} · N={n}", fontsize=8)
        for j, beta in enumerate(BETAS):
            fit = next((r["selected"] for r in cases if
                        (r["target"], r["n_primitives"], r["beta"]) == (name, n, beta)), None)
            if fit:
                pred = model.predict(points, fit["centers"], fit["half_widths"], beta, fit["coefficients"])
                axes[i, j+1].imshow(pred.reshape(len(x),len(x)), origin="lower", cmap="gray", vmin=0, vmax=1)
                axes[i, j+4].imshow((pred-truth).reshape(len(x),len(x)), origin="lower", cmap="RdBu_r", vmin=-1, vmax=1)
            for panel, text in ((j+1, f"β{beta} fit"), (j+4, f"β{beta} residual")):
                axes[i, panel].set_title(text if fit else f"{text} unavailable", fontsize=7)
        for axis in axes[i]:
            axis.set_xticks([])
            axis.set_yticks([])
    for ext in ("png", "pdf"):
        fig.savefig(output/f"stage6c2_reconstructions.{ext}", dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("verify", "timing", "smoke", "pilot"))
    parser.add_argument("--validation", required=True, type=Path, help="Passing Stage 6C.1 validation JSON")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--evaluations", type=int)
    parser.add_argument("--timing-report", type=Path, help="Reviewed passing timing report required by pilot mode")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    source = metadata(args.validation)
    validation = json.loads(args.validation.read_text(encoding="utf-8"))["summary"]
    if not (validation["passed"] and validation["integration_tolerance"] == INTEGRATION_TOL and
            validation["practical_margin"] == PRACTICAL_MARGIN):
        parser.error("Stage 6C.1 validation did not pass with the required thresholds")
    approved = None
    if args.mode == "pilot":
        if args.timing_report is None or args.evaluations is None:
            parser.error("Pilot requires reviewed --timing-report and an explicit --evaluations ceiling")
        data = json.loads(args.timing_report.read_text(encoding="utf-8"))["summary"]
        if not (data["mode"] == "timing" and data["passed"] and data["total_configurations"] == 9 and
                data["stage6c1_validation"]["sha256"] == source["sha256"] and
                args.evaluations <= data["objective_evaluation_ceiling"]):
            parser.error("Pilot exceeds the reviewed timing budget or has incompatible evidence")
        approved = metadata(args.timing_report)
    args.evaluations = args.evaluations if args.evaluations is not None else (300 if args.mode == "timing" else 20)
    if not 2 <= args.evaluations <= 300 or args.mode == "verify" and args.resume:
        parser.error("Use a budget between 2 and 300. Verify mode starts in a fresh directory.")
    begin = perf_counter()
    if args.mode == "verify":
        args.output.mkdir(parents=True, exist_ok=False)
        tables = verify()
    else:
        tables = run(args, source, approved)
        tables["mse_vs_budget"] = [
            {k: r[k] for k in ("target", "beta", "n_primitives", "optimisation_status",
                              "monotonicity_passed", "fixed_reference_check_passed")} |
            dict(best_validated_mse=r["selected"]["independent_gauss_mse"] if r["selected"] else None,
                 selected_label=r["selected"]["label"] if r["selected"] else None)
            for r in tables["configurations"]
        ]
    summary = summarize(tables, args.evaluations, args.mode, source, perf_counter()-begin)
    write(args.output, tables, summary, stem="stage6c2_summary", write_notes=False)
    if args.mode in ("smoke", "pilot"):
        plot_reconstructions(tables, args.output)
    counts = (f"{summary['reduced_derivative_checks']} derivatives, {summary['active_bound_checks']} with active bounds"
              if args.mode == "verify" else
              f"{summary['validated_configurations']}/{summary['total_configurations']} cases, "
              f"{summary['objective_evaluations']} objective evaluations")
    print(f"{args.mode}: {counts} | {'PASS' if summary['passed'] else 'FAIL'} | "
          f"{args.output/'stage6c2_summary.json'}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
