"""Run the bounded 1D Stage 6A audit from the repository root."""

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import matplotlib
import mpmath
import numpy as np
import scipy

from . import analytical, normalization, pilot
from .numerics import BETAS
from .targets import development_targets

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {1: "#2166ac", 2: "#b35806", 4: "#23845e"}


def write_table(output, name, rows):
    def cell(value):
        return json.dumps(value, allow_nan=False) if isinstance(value, (list, dict)) else value

    with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: cell(v) for k, v in row.items()} for row in rows)


def save_figure(fig, directory, name):
    for suffix in ("pdf", "png"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_analytical(rows, directory):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), constrained_layout=True)
    for target, axis in zip(analytical.TARGETS, axes):
        for beta in BETAS:
            series = [r for r in rows if r["target"] == target and r["beta"] == beta]
            line, = axis.loglog([r["domain_scale_ratio"] for r in series],
                                [r["stable_mse"] for r in series], ".-", color=COLORS[beta],
                                label=rf"$\beta={beta}$")
            axis.loglog([r["domain_scale_ratio"] for r in series],
                        [r["mp_projection_mse"] for r in series], "o", fillstyle="none",
                        markersize=3, color=line.get_color())
        axis.set(title=target.capitalize(), xlabel="Domain half-width / scale")
    axes[0].set_ylabel("Uniform-domain MSE")
    axes[-1].legend(frameon=False)
    save_figure(fig, directory, "asymptotic_verification")


def plot_pilot(rows, directory):
    targets = development_targets()
    for ratio in pilot.WIDTH_RATIOS:
        fig, axes = plt.subplots(3, 4, figsize=(12.0, 7.2), constrained_layout=True)
        for target, axis in zip(targets, axes.flat):
            for beta in BETAS:
                series = [r for r in rows if r["target"] == target.name and
                          r["beta"] == beta and r["width_ratio"] == ratio]
                # Constant fits are at roundoff and may be exactly zero.
                scores = [max(r["integrated_mse"], 1e-32) for r in series]
                axis.semilogy(pilot.BUDGETS, scores, ".-", color=COLORS[beta], label=rf"$\beta={beta}$")
            axis.set(title=target.name.replace("/", " / ").replace("_", " "), xticks=pilot.BUDGETS)
        fig.supxlabel("Primitive budget")
        fig.supylabel("Integrated MSE")
        axes[0, -1].legend(frameon=False, fontsize="small")
        fig.suptitle(f"Half-maximum width / spacing = {ratio:g} · display floor $10^{{-32}}$")
        save_figure(fig, directory, f"budget_error_width_ratio_{str(ratio).replace('.', 'p')}")


def make_report(datasets, analytical_summary, elapsed):
    rows = datasets["pilot_fits"]
    gaps = datasets["paired_gaps"]
    bounded = datasets["bounded_sensitivity"]
    norms = datasets["normalization"]
    constant_max = max(r["integrated_mse"] for r in rows if r["family"] == "constant")
    qualified = [r for r in rows if r["integration_ok"] and r["solver_ok"]]
    unresolved = [r for r in gaps if r["comparison_status"] == "unresolved"]
    smallest_width = min(r["half_maximum_width"] for r in rows)
    tight = [r for r in rows if r["half_maximum_width"] == smallest_width]
    largest_condition = max(rows, key=lambda r: r["condition_number"])
    status = dict(
        analytical=analytical_summary,
        normalization_passed=all(r["passed"] for r in norms),
        max_normalization_relative_error=max(r["max_relative_error"] for r in norms),
        fits=len(rows), qualified_fits=len(qualified),
        unresolved_comparisons=len(unresolved), total_comparisons=len(gaps),
        max_constant_mse=constant_max, min_half_maximum_width=smallest_width,
        smallest_width_checks_passed=all(r["integration_ok"] and r["solver_ok"] for r in tight),
        max_solver_mse_difference=max(r["max_solver_mse_difference"] for r in rows),
        max_grid_mse_difference=max(r["max_grid_mse_difference"] for r in rows),
        largest_condition_case={k: largest_condition[k] for k in
                                ("target", "n_primitives", "width_ratio", "beta", "condition_number")},
        bounded_fit_count=len(bounded), bounded_all_passed=all(r["passed"] for r in bounded),
        bounded_active_fits=sum(r["n_bound_active"] > 0 for r in bounded),
        max_bounded_mse_change=max(r["mse_change"] for r in bounded),
        elapsed_seconds=elapsed,
    )
    status["passed"] = (analytical_summary["passed"] and status["normalization_passed"] and
                        status["smallest_width_checks_passed"] and status["bounded_all_passed"] and
                        len(qualified) == len(rows) and constant_max < 1e-26)
    status["resolved_winners_by_target"] = {
        t.name: {str(beta): sum(r["target"] == t.name and r["numerically_undefeated_betas"] == [beta]
                              for r in datasets["kernel_rankings"]) for beta in BETAS}
        for t in development_targets()
    }
    return status


def render_report(status):
    a = status["analytical"]
    rows = [
        "# Stage 6A numerical validation", "",
        f"Verification passed: {status['passed']}.",
        "",
        "| Target | Beta | Fitted order | Predicted order |",
        "| --- | ---: | ---: | ---: |",
    ]
    rows.extend(f"| {r['target']} | {r['beta']} | {r['fitted_slope']:.6f} | {r['expected_order']} |"
                for r in a["slopes"])
    rows.extend([
        "", f"Stable residual vs independent multiprecision projection, maximum relative "
        f"disagreement {a['max_stable_reference_relative_error']:.3e}. "
        f"Changing the projection calculation from 80 to 100 decimal digits changed "
        f"the MSE by at most {a['max_reference_precision_relative_change']:.3e} relatively. "
        f"The smallest stable MSE is {a['min_stable_mse']:.3e}. "
        f"Direct float64 subtraction produced {a['naive_nonpositive_count']} nonpositive errors. "
        f"A constant represented by the free intercept alone had MSE "
        f"{a['max_constant_with_intercept_mse']:.3e} for every beta.",
        "", f"Mass and second-moment quadrature, maximum relative disagreement "
        f"{status['max_normalization_relative_error']:.3e}.",
        "", f"{status['qualified_fits']} of {status['fits']} fixed-dictionary fits passed "
        "the solver and integration checks. Maximum solver MSE discrepancy "
        f"{status['max_solver_mse_difference']:.3e}. Maximum grid MSE discrepancy "
        f"{status['max_grid_mse_difference']:.3e}. Smallest half-width "
        f"{status['min_half_maximum_width']:g}. Affine reproduction was measured without "
        "imposing an exactness criterion.",
        "", f"{status['unresolved_comparisons']} of {status['total_comparisons']} pairwise "
        "comparisons are numerically unresolved. See `paired_gaps.csv` for all gaps, "
        "empirical error envelopes and unresolved statuses. Well-resolved gaps can "
        "still be scientifically negligible.",
        "", f"{status['bounded_active_fits']} of {status['bounded_fit_count']} bounded fits "
        "had an active bound. Maximum integrated MSE increase "
        f"{status['max_bounded_mse_change']:.3e}.",
        "", "The one-atom reversal is restricted to the fixed-scale, intercept-free lemma. "
        "The pilot rankings concern these developmental fields and fixed dictionaries. "
        "They do not establish a general ordering or support inference over independent target draws.",
        "",
    ])
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the audit")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    print("Checking the centered one-atom lemma", flush=True)
    lemma, analytical_summary = analytical.verify()
    print("Checking full-support normalization", flush=True)
    norms = normalization.verify()
    fits, bounded, gaps, rankings = pilot.run(lambda msg: print(msg, flush=True))
    datasets = dict(
        analytical_projection=lemma, normalization=norms, pilot_fits=fits,
        bounded_sensitivity=bounded, paired_gaps=gaps, kernel_rankings=rankings,
    )
    for name, rows in datasets.items():
        write_table(args.output, name, rows)
    plot_analytical(lemma, args.output)
    plot_pilot(fits, args.output)
    status = make_report(datasets, analytical_summary, time.perf_counter() - start)
    setup = dict(
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        matplotlib=matplotlib.__version__, mpmath=mpmath.__version__, domain=[-1, 1],
        betas=BETAS, budgets=pilot.BUDGETS, width_ratios=pilot.WIDTH_RATIOS,
        sigma_rcond=pilot.RCOND, grid_mse_atol=pilot.GRID_ATOL, solver_mse_atol=pilot.SOLVER_ATOL,
        target_bank="stage6a_development", target_sampling="deterministic",
    )
    (args.output / "stage6a_summary.json").write_text(
        json.dumps(dict(setup=setup, validation=status, **datasets), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (args.output / "numerical_validation.md").write_text(render_report(status), encoding="utf-8")
    print(f"Verification passed: {status['passed']} ({status['elapsed_seconds']:.1f} s)")
    print(f"Report: {args.output.resolve()}")
    return 0 if status["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
