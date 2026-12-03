"""Publication-style figures from the saved Stage 6B.3 tables."""

from collections import Counter

import matplotlib
import numpy as np

from .learned import basis, pack
from .numerics import BETAS
from .run_stage6b import CONTRASTS, MARGIN, NAMES
from .run_stage6a import COLORS
from .targets import development_targets

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from matplotlib.lines import Line2D

BUDGETS = (1, 2, 4, 8, 16)
LABELS = dict(zip(NAMES, ("Quadratic", "Sharp step", "8-cycle texture", "2-cycle texture",
                         "16-cycle texture", "Thin interval", "Wide interval", "Smooth step")))
KERNELS = [Line2D([0], [0], color=COLORS[b], marker="o", label=rf"$\beta={b}$") for b in BETAS]


def save(fig, output, name):
    for ext in ("pdf", "png"):
        fig.savefig(output/f"{name}.{ext}", dpi=260, bbox_inches="tight")
    plt.close(fig)


def budget_figure(rows, output, intervals=False):
    names = ("interval/half_width_0.03125", "interval/half_width_0.125") if intervals else NAMES
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), layout="constrained") if intervals else plt.subplots(
        2, 4, figsize=(10, 5.1), layout="constrained")
    for axis, name in zip(axes.flat, names):
        for beta in BETAS:
            r = sorted((r for r in rows if r["target"] == name and r["beta"] == beta),
                       key=lambda r: r["n_primitives"])
            n, values = [q["n_primitives"] for q in r], [q["integrated_mse"] for q in r]
            axis.plot(n, values, color=COLORS[beta], marker="o", markersize=3.5)
            if intervals:
                axis.plot(n, [q["best_same_cap_fixed_mse"] for q in r], ls=":", color=COLORS[beta], alpha=.8)
        axis.set(title=LABELS[name], yscale="log")
        axis.set_xscale("log", base=2)
        ticks = BUDGETS if intervals else BUDGETS[:-1]+((16,) if "interval" in name else ())
        axis.set_xticks(ticks, labels=[str(x) for x in ticks])
        axis.grid(axis="y", alpha=.16)
    handles = KERNELS + ([Line2D([0], [0], color=".4", ls=":", label="Best same-cap fixed")] if intervals else [])
    axes.flat[0].legend(handles=handles, frameon=False, fontsize=7, loc="best")
    fig.supxlabel("Primitive budget")
    fig.supylabel("Integrated MSE")
    save(fig, output, "interval_budget_curves" if intervals else "approximation_budget_curves")


def gaps_figure(rows, output):
    settings = [(n, size) for n in NAMES for size in BUDGETS if any(
        r["target"] == n and r["n_primitives"] == size for r in rows)]
    pair_ids = [(1, 2), (1, 4), (2, 4)]
    index = {(r["target"], r["n_primitives"], r["left_beta"], r["right_beta"]): r for r in rows}
    matrix = np.array([[index[(name, count) + pair]["delta_mse"] for pair in pair_ids] for name, count in settings])
    limit = max(np.max(np.abs(matrix)), MARGIN)
    fig, ax = plt.subplots(figsize=(6.7, 9.2), layout="constrained")
    chart = ax.imshow(matrix, aspect="auto", cmap="RdBu_r",
                      norm=SymLogNorm(linthresh=MARGIN, vmin=-limit, vmax=limit))
    for i, (name, count) in enumerate(settings):
        for j, pair in enumerate(pair_ids):
            r = index[(name, count) + pair]
            marker = ("−" if r["practical_direction"] < 0 else "+") if r["practical_direction"] else (
                "?" if "unresolved" in r["status"] else "·")
            ax.text(j, i, marker, ha="center", va="center", fontsize=8,
                    color="white" if abs(chart.norm(r["delta_mse"])-.5) > .33 else "black")
    ax.set_yticks(range(len(settings)), [f"{LABELS[n]} · {size}" for n, size in settings], fontsize=7)
    ax.set_xticks(range(3), [f"β{a} − β{b}" for a, b in pair_ids])
    ax.set_title("Practical margin ±10⁻⁴ · −/+ outside · · inside · ? unresolved", fontsize=9)
    fig.colorbar(chart, ax=ax, label="Integrated MSE difference")
    save(fig, output, "signed_pairwise_gaps")


def correspondence_figure(rows, output):
    history = [r for r in rows if r["historical_reversal"]]
    fig, ax = plt.subplots(figsize=(8.2, 3.1), layout="constrained")
    outcomes = ["persistent", "opposite_reversal", "loss_of_practical_reversal", "numerically_unresolved", "unavailable"]
    labels = ["Persistent", "Opposite reversal", "Loss of practical reversal", "Numerically unresolved", "Unavailable"]
    bar_colors = ["#287e52", "#764da2", "#ce9254", "#9aadd0", "#bdbdbd"]
    base = np.zeros(len(CONTRASTS))
    for outcome, label, color in zip(outcomes, labels, bar_colors):
        values = [sum((r["target_a"], r["target_b"]) == key and r["outcome"] == outcome for r in history)
                  for key in CONTRASTS]
        ax.barh(range(len(values)), values, left=base, color=color, label=label)
        base += values
    ax.set_yticks(range(len(CONTRASTS)), [f"{LABELS[a]} / {LABELS[b]}" for a, b in CONTRASTS])
    ax.invert_yaxis()
    ax.set_xlabel("Historical fixed-width reversal rows")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(.5, -0.23), ncol=3)
    save(fig, output, "fixed_learned_correspondence")


def functions_figure(rows, output):
    # Freeze the representative examples by structure and budget, without
    # consulting their errors or ranking outcomes.
    fixtures = (("step/sharp", 4), ("texture/cycles_16", 4),
                ("interval/half_width_0.03125", 16), ("interval/half_width_0.125", 16))
    targets = {t.name: t for t in development_targets()}
    x = np.linspace(-1, 1, 4097)
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 4.4), sharex=True, layout="constrained")
    for i, (name, count) in enumerate(fixtures):
        actual = targets[name].evaluate(x)
        axes[0, i].plot(x, actual, color=".25", ls="--", lw=1.15, label="Target")
        for r in rows:
            if r["target"] != name or r["n_primitives"] != count:
                continue
            y = basis(x, pack(r["centers"], r["half_widths"]), r["beta"]) @ r["coefficients"]
            axes[0, i].plot(x, y, color=COLORS[r["beta"]], lw=.9)
            axes[1, i].plot(x, y-actual, color=COLORS[r["beta"]], lw=.9)
        axes[0, i].set_title(f"{LABELS[name]} · N={count}", fontsize=9)
        axes[1, i].axhline(0, color=".5", lw=.6)
    axes[0, 0].set_ylabel("Reconstruction")
    axes[1, 0].set_ylabel("Signed residual")
    axes[0, 0].legend(handles=KERNELS+[Line2D([0], [0], color=".25", ls="--", label="Target")],
                      frameon=False, fontsize=7, loc="best", ncol=2)
    fig.supxlabel("Spatial coordinate")
    save(fig, output, "representative_functions_and_residuals")


def reliability_figure(audit, flips, output):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
    classes = sorted({r[k] for r in audit for k in ("pilot_class", "recovery_class", "final_class") if r[k]})
    mapping = {
        "empirically_stable_on_checked_diagnostics": "Empirically stable",
        "budget_exhausted_negligible_observed_change": "Budget exhausted, small gain",
        "solver_stop_negligible_observed_change": "Solver stopped, small gain",
        "practical_optimization_uncertainty": "Practical uncertainty",
        "empirical_optimization_uncertainty": "Empirical uncertainty",
        "stationarity_unresolved": "Stationarity unresolved",
        "diagnostics_unavailable": "Diagnostics unavailable",
        "numerically_unresolved": "Numerically unresolved",
    }
    for i, (label, key) in enumerate(zip(("Pilot", "Recovery", "Final"), ("pilot_class", "recovery_class", "final_class"))):
        counts = Counter(r[key] for r in audit)
        axes[0].barh(np.arange(len(classes))+(i-1)*.23, [counts[c] for c in classes], height=.21,
                     color=("#989898", "#72a1c2", "#285c7e")[i], label=label)
    axes[0].set_yticks(range(len(classes)), [mapping.get(c, c) for c in classes], fontsize=7)
    axes[0].set_xlabel("Configurations")
    axes[0].legend(frameon=False, fontsize=7)
    cohorts = [[r for r in flips if r["covered"]], [r for r in flips if r["stable_only"]],
               [r for r in flips if r["covered"] and not r["practical_optimization_sensitive"]]]
    all_counts = [len(g) for g in cohorts]
    rev = [sum(bool(r["practical_reversal"]) for r in g) for g in cohorts]
    axes[1].barh(range(3), all_counts, color="#dce5ec", label="Covered contrasts")
    axes[1].barh(range(3), rev, color="#287e52", label="Practical reversals")
    axes[1].set_yticks(range(3), ["All validated", "Empirically stable only", "Exclude practical uncertainty"])
    axes[1].set_xlabel("Unique learned contrasts")
    axes[1].legend(frameon=False, fontsize=7)
    save(fig, output, "optimization_reliability_sensitivity")


def plot_all(tables, output):
    budget_figure(tables["authoritative_registry"], output)
    gaps_figure(tables["pairwise_comparisons"], output)
    correspondence_figure(tables["fixed_learned_correspondence"], output)
    budget_figure(tables["interval_fits"], output, intervals=True)
    functions_figure(tables["authoritative_registry"], output)
    reliability_figure(tables["reliability_audit"], tables["ranking_reversals"], output)
