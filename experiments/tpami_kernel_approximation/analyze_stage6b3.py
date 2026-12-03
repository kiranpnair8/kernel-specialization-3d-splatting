"""Analyze frozen Stage 6A and final Stage 6B results without fitting."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations, product
import json
import math
from pathlib import Path

from . import learned as ld
from .audit_stage6b_optimization import reliability
from .evaluation_refinement import REPLAY_ATOL
from .numerics import BETAS
from .recover_stage6b2 import config, identifier
from .run_stage6b import BUDGETS, CONTRASTS, MARGIN, NAMES, stage6a_inputs, write
from .run_stage6b2 import metadata
from .run_stage6b2b import INTERVALS, classification

PAIRS = tuple(combinations(BETAS, 2))
ALL_BUDGETS = (*BUDGETS, 16)
STABLE = "empirically_stable_on_checked_diagnostics"
PRACTICAL = "practical_optimization_uncertainty"
SENSITIVE = {PRACTICAL, "empirical_optimization_uncertainty", "stationarity_unresolved", "numerically_unresolved"}
EXPECTED = set(product(NAMES, BETAS, BUDGETS)) | set(product(INTERVALS, BETAS, (16,)))


def index(rows, key=config):
    result = {key(r): r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate configuration or trial identity")
    return result


def read_inputs(paths):
    sources = {name: metadata(path) for name, path in paths.items()}
    data = {name: (stage6a_inputs(path) if name == "stage6a" else json.loads(path.read_text(encoding="utf-8")))
            for name, path in paths.items()}
    c, t, r, p = (data[k]["summary"] for k in ("closure", "targeted", "recovery", "pilot"))
    links = [(c["targeted_source"], "targeted"), (c["recovery_source"], "recovery"),
             (r["source"], "pilot"), (p["stage6a"], "stage6a")]
    links.extend((t["inputs"][k], k) for k in ("pilot", "recovery", "stage6a"))
    if any(link["sha256"] != sources[name]["sha256"] for link, name in links):
        raise ValueError("The saved results do not match their recorded source hashes")
    if not (c["passed"] and c["registry_gate_passed"] and c["registry_count"] == 102 and
            c["n16_monotonicity_and_fixed_passes"] == 6 and not c["unresolved_candidate_search"] and
            c["safely_dominated"] and r["passed"] and t["mode"] == "targeted" and p["mode"] == "pilot"):
        raise ValueError("The complete passing Stage 6B numerical closure is required")
    return data, sources


def build_registry(data):
    closure, targeted, recovery, pilot = (data[k] for k in ("closure", "targeted", "recovery", "pilot"))
    final = index(targeted["validated_incumbents"])
    closed = index(closure["registry_closure"])
    old = index(pilot["best_fits"])
    recovered = index(recovery["selection_recovery"])
    original_keys = {k for k in EXPECTED if k[-1] != 16}
    if final.keys() != EXPECTED or closed.keys() != EXPECTED or old.keys() != original_keys or recovered.keys() != original_keys:
        raise ValueError("Expected exactly 102 final and 96 pre-extension configurations")
    trials = index([r for r in pilot["restarts"] if "centers" in r], lambda r: (*config(r), identifier(r)))
    newest = index([r for r in targeted["targeted_restarts"] if r["validated"]],
                   lambda r: (*config(r), r["candidate_id"]))
    rows = []
    for key, saved in sorted(final.items()):
        name, beta, n = key
        c = closed[key]
        mse, envelope = c["mse"], c["replayed_grid_envelope"]
        if not (all(c[k] for k in ("numerical_valid", "monotonicity_passed", "fixed_reference_check_passed",
                                  "beats_saved_validated_trials")) and saved["validated"] and
                c["candidate_id"] == saved["candidate_id"] and math.isfinite(mse) and 0 <= envelope <= ld.GRID_TOL and
                0 <= mse and abs(saved["integrated_mse"]-mse) <= REPLAY_ATOL):
            raise ValueError(f"Invalid final incumbent: {key}")
        trial_key = (*key, saved["candidate_id"])
        details = newest.get(trial_key) or trials.get(trial_key) or saved
        a, centers, widths = (saved[k] for k in ("coefficients", "centers", "half_widths"))
        if len(a) != n+1 or len(centers) != n or len(widths) != n:
            raise ValueError(f"Incorrect saved parameter count: {key}")
        r = recovered.get(key)
        original_mse = old[key]["selected"]["integrated_mse"] if key in old else None
        recovered_mse = r["revised_selected_mse"] if r else None
        opt_class = saved["updated_classification"]
        if c.get("closure_unresolved_candidate_search") is False and opt_class == "numerically_unresolved":
            # Closure resolved the only numerical issue. Apply the exact
            # existing 6B.2b classification to the SAME saved gains/status.
            bank = [b for b in targeted["bank_gains"] if config(b) == key]
            opt_class = classification(saved, False, [b["bank_gain"] for b in bank],
                                       any(x["termination"] == "budget" for x in
                                           targeted["targeted_restarts"] if config(x) == key))
        rows.append(dict(
            target=name, beta=beta, n_primitives=n, n_parameters=3*n+1, integrated_mse=mse,
            numerical_envelope=envelope, saved_targeted_envelope=saved["refined_grid_envelope"],
            candidate_id=saved["candidate_id"], source=saved.get("source"), protocol=saved["protocol"],
            provenance="closed_stage6b2b_registry", projected_gradient=saved["projected_gradient"],
            coefficient_kkt=details.get("inner_kkt"), condition_number=details.get("condition_number"),
            termination=saved["termination"], n_center_bounds=sum(abs(abs(x)-1) <= 1e-8 for x in centers),
            n_width_bounds=sum(min(abs(x-ld.MIN_WIDTH), abs(x-ld.MAX_WIDTH)) <= 1e-8 for x in widths),
            n_active_coeff_bounds=sum(abs(abs(x)-ld.CAP) <= 1e-9 for x in a),
            n_inactive=sum(abs(x) <= ld.INACTIVE_TOL for x in a[1:]),
            cancellation_fraction=saved["cancellation_fraction"],
            optimization_classification=opt_class, targeted_saved_classification=saved["updated_classification"],
            recovered_classification=r["revised_empirical_classification"] if r else None,
            original_classification=old[key]["empirical_classification"] if key in old else None,
            empirically_stable=opt_class == STABLE, optimization_sensitive=opt_class in SENSITIVE,
            optimization_unchecked=opt_class == "diagnostics_unavailable",
            original_mse=original_mse, recovered_mse=recovered_mse,
            original_to_final_gain=original_mse-mse if original_mse is not None else None,
            recovery_to_final_gain=recovered_mse-mse if recovered_mse is not None else None,
            centers=centers, half_widths=widths, coefficients=a,
        ))
    return rows


def gap(a, b, ea, eb):
    delta = a-b
    envelope = ea+eb
    lower = abs(delta)-envelope
    direction = (1 if delta > 0 else -1) if lower > 0 else 0
    practical = direction if lower > MARGIN else 0
    within = abs(delta)+envelope <= MARGIN
    status = ("practically_resolved" if practical else "numerically_unresolved" if not direction else
              "within_practical_margin" if within else "margin_boundary_unresolved")
    return dict(delta_mse=delta, numerical_envelope_sum=envelope, numeric_direction=direction,
                practical_direction=practical, within_practical_margin=within, status=status)


def paired(registry):
    rows = index(registry)
    out = []
    for name, n in sorted({(k[0], k[2]) for k in rows}):
        for left, right in PAIRS:
            a, b = rows[name, left, n], rows[name, right, n]
            g = gap(a["integrated_mse"], b["integrated_mse"], a["numerical_envelope"], b["numerical_envelope"])
            out.append(dict(target=name, n_primitives=n, left_beta=left, right_beta=right, **g,
                            left_mse=a["integrated_mse"], right_mse=b["integrated_mse"],
                            raw_lower_beta=left if g["delta_mse"] < 0 else right if g["delta_mse"] > 0 else None,
                            numerical_preferred_beta=left if g["numeric_direction"] < 0 else
                            right if g["numeric_direction"] > 0 else None,
                            practical_preferred_beta=left if g["practical_direction"] < 0 else
                            right if g["practical_direction"] > 0 else None,
                            left_class=a["optimization_classification"], right_class=b["optimization_classification"],
                            stable_only=a["empirically_stable"] and b["empirically_stable"],
                            optimization_sensitive=a["optimization_sensitive"] or b["optimization_sensitive"],
                            practical_optimization_sensitive=PRACTICAL in (a["optimization_classification"],
                                                                           b["optimization_classification"]),
                            optimization_unchecked=a["optimization_unchecked"] or b["optimization_unchecked"]))
    return out


def reversals(pairs):
    table = {(r["target"], r["n_primitives"], r["left_beta"], r["right_beta"]): r for r in pairs}
    rows = []
    for (first, second), n, (left, right) in product(CONTRASTS, ALL_BUDGETS, PAIRS):
        a, b = (table.get((name, n, left, right)) for name in (first, second))
        available = a is not None and b is not None
        flip = available and a["practical_direction"]*b["practical_direction"] == -1
        rows.append(dict(
            target_a=first, target_b=second, n_primitives=n, left_beta=left, right_beta=right, covered=available,
            learned_gap_a=a["delta_mse"] if a else None, learned_gap_b=b["delta_mse"] if b else None,
            practical_direction_a=a["practical_direction"] if a else None,
            practical_direction_b=b["practical_direction"] if b else None,
            pair_status_a=a["status"] if a else None, pair_status_b=b["status"] if b else None,
            within_practical_margin_a=a["within_practical_margin"] if a else None,
            within_practical_margin_b=b["within_practical_margin"] if b else None,
            practical_reversal=flip if available else None,
            stable_only=(a["stable_only"] and b["stable_only"]) if available else None,
            optimization_sensitive=(a["optimization_sensitive"] or b["optimization_sensitive"]) if available else None,
            practical_optimization_sensitive=(a["practical_optimization_sensitive"] or
                                               b["practical_optimization_sensitive"]) if available else None,
            optimization_unchecked=(a["optimization_unchecked"] or b["optimization_unchecked"]) if available else None,
        ))
    return rows


def fixed_comparison(data, registry, flips):
    learned = index(registry)
    fixed = index(data["stage6a"]["pilot_fits"], lambda r: (*config(r), r["width_ratio"]))
    capped = index(data["closure"]["fixed_reference_closure"], lambda r: (*config(r), r["candidate_id"]))
    reference_envelope = index(data["recovery"]["replayed_fixed_references"] +
                               data["targeted"]["same_cap_n16_references"],
                               lambda r: (*config(r), r["candidate_id"]))
    if capped.keys() != reference_envelope.keys():
        raise ValueError("Closure fixed-reference provenance is incomplete")
    # The references come from two stages but both carry a lattice ratio in their ID.
    cap_by_ratio = {}
    for key, row in capped.items():
        ratio = float(key[-1].split("/")[1].removeprefix("lattice_"))
        cap_by_ratio[key[:3] + (ratio,)] = row | {"envelope": reference_envelope[key]["refined_grid_envelope"]}
    if any(not r["passed"] for r in capped.values()):
        raise ValueError("A same-cap fixed reference failed closure")
    comparisons = []
    for key, f in sorted(fixed.items()):
        fit, cap = learned.get(key[:3]), cap_by_ratio.get(key)
        # N=16 is deliberately available only for the interval targets.
        comparisons.append(dict(
            target=key[0], beta=key[1], n_primitives=key[2], width_ratio=key[3],
            historical_unrestricted_mse=f["integrated_mse"], same_cap_fixed_mse=cap["fixed_mse"] if cap else None,
            learned_mse=fit["integrated_mse"] if fit else None, learned_available=fit is not None,
            same_cap_admissible=cap is not None,
            same_cap_learning_gain=cap["fixed_mse"]-fit["integrated_mse"] if cap and fit else None,
        ))
    correspondence = []
    for r, ratio in product(flips, ld.LATTICE_RATIOS):
        a, b, n, left, right = (r[k] for k in ("target_a", "target_b", "n_primitives", "left_beta", "right_beta"))
        keys = [(target, beta, n, ratio) for target, beta in product((a, b), (left, right))]
        source = [fixed[k]["integrated_mse"] for k in keys]
        old_a, old_b = source[0]-source[1], source[2]-source[3]
        was = abs(old_a) > MARGIN and abs(old_b) > MARGIN and old_a*old_b < 0
        cap = [cap_by_ratio[k]["fixed_mse"] for k in keys] if all(k in cap_by_ratio for k in keys) else None
        cap_a, cap_b = (cap[0]-cap[1], cap[2]-cap[3]) if cap else (None, None)
        cap_reversal = None
        if cap:
            env = [cap_by_ratio[k]["envelope"] for k in keys]
            first_gap, second_gap = (gap(cap[i], cap[i+1], env[i], env[i+1]) for i in (0, 2))
            cap_reversal = first_gap["practical_direction"] * second_gap["practical_direction"] == -1
        if not r["covered"]:
            outcome = "unavailable"
        elif not was:
            outcome = "no_historical_reversal"
        elif r["practical_reversal"]:
            outcome = "persistent" if old_a*r["learned_gap_a"] > 0 else "opposite_reversal"
        elif not (r["within_practical_margin_a"] or r["within_practical_margin_b"]) and any(
                r[k] in ("numerically_unresolved", "margin_boundary_unresolved")
                for k in ("pair_status_a", "pair_status_b")):
            outcome = "numerically_unresolved"
        else:
            outcome = "loss_of_practical_reversal"
        correspondence.append(r | dict(
            width_ratio=ratio, historical_gap_a=old_a, historical_gap_b=old_b, historical_reversal=was,
            same_cap_gap_a=cap_a, same_cap_gap_b=cap_b, same_cap_both_available=cap is not None,
            same_cap_practical_reversal=cap_reversal,
            learned_loss_of_practical_preference=(
                r["within_practical_margin_a"] or r["within_practical_margin_b"]
                if r["covered"] and was else None),
            outcome=outcome,
        ))
    if len(correspondence) != 225 or sum(r["historical_reversal"] for r in correspondence) != 42:
        raise ValueError("Stage 6A replay did not yield 42 historical reversals out of 225")
    return comparisons, correspondence


def audit_reliability(data, registry):
    before = index(data["pilot"]["best_fits"])
    after = index(data["recovery"]["selection_recovery"])
    replayed = defaultdict(list)
    for r in data["recovery"]["replayed_candidates"]:
        if r["protocol"] == "paired" and r["feasible"] and r["historical_replay_passed"] and not r["refined_grid_sensitive"]:
            replayed[config(r)].append(r)
    attempts = Counter(config(r) for r in data["targeted"]["targeted_restarts"])
    audit = []
    for r in registry:
        key = config(r)
        old, recovered = before.get(key), after.get(key)
        old_gains = old["gains_vs_paired"] if old else {}
        new_gains = recovered["revised_gains_vs_paired"] if recovered else {}
        counterfactual = None
        n1_only = None
        paired_changed = None
        if old:
            baseline = min(replayed[key], key=lambda x: x["integrated_mse"], default=None)
            paired_changed = (baseline["candidate_id"] != identifier(old["paired"])) if baseline else None
            with_n1 = old_gains | {"n1_search": new_gains.get("n1_search")}
            n1_only = reliability(old["paired"] | {"invalid_inner_evaluations": old["invalid_inner_evaluations"]},
                                  (max(0., g) if g is not None else None for g in with_n1.values()))
            if baseline:
                counterfactual = reliability(
                    baseline | {"grid_sensitive": baseline["refined_grid_sensitive"],
                                "invalid_inner_evaluations": old["invalid_inner_evaluations"]},
                    (max(0., g) if g is not None else None for k, g in new_gains.items() if k != "n1_search"))
        audit.append(dict(
            target=key[0], beta=key[1], n_primitives=key[2], pilot_class=r["original_classification"],
            recovery_class=r["recovered_classification"], targeted_class=r["targeted_saved_classification"],
            final_class=r["optimization_classification"], optimization_attempts_since_recovery=attempts[key],
            recovery_selected_changed=recovered["selection_changed"] if recovered else None,
            paired_recovery_baseline_changed=paired_changed, refit_during_recovery=False,
            original_gains=old_gains, recovered_gains=new_gains,
            recovery_class_without_n1_comparison=counterfactual, original_rule_plus_saved_n1=n1_only,
            stable_gained_at_recovery=bool(old and r["original_classification"] != STABLE and
                                           r["recovered_classification"] == STABLE),
            optimization_sensitive=r["optimization_sensitive"], final_projected_gradient=r["projected_gradient"],
        ))
    return audit


def interval_results(registry, pairs, fixed, correspondence):
    rows = []
    for r in registry:
        if r["target"] not in INTERVALS:
            continue
        half = float(r["target"].rsplit("_", 1)[1])
        # The interval has length 2*half on a length-2 domain, with a
        # 0.6 intensity step. Use constant-baseline variance as a scale.
        variance = .6**2*half*(1-half)
        references = [f["same_cap_fixed_mse"] for f in fixed if config(f) == config(r) and f["same_cap_admissible"]]
        previous = max((q for q in registry if q["target"] == r["target"] and q["beta"] == r["beta"] and
                        q["n_primitives"] < r["n_primitives"]), key=lambda q: q["n_primitives"], default=None)
        best_fixed = min(references) if references else None
        rows.append(dict(
            **{k: r[k] for k in ("target", "beta", "n_primitives", "integrated_mse", "optimization_classification")},
            target_foreground_fraction=half, target_variance=variance, mse_over_target_variance=r["integrated_mse"]/variance,
            best_same_cap_fixed_mse=best_fixed,
            learning_mse_reduction=best_fixed-r["integrated_mse"] if best_fixed is not None else None,
            previous_budget_mse_reduction=previous["integrated_mse"]-r["integrated_mse"] if previous else None,
        ))
    gaps = [r | {"delta_over_target_variance": r["delta_mse"] /
                 (.6**2*float(r["target"].rsplit("_", 1)[1])*(1-float(r["target"].rsplit("_", 1)[1])))}
            for r in pairs if r["target"] in INTERVALS]
    orders = []
    for n in ALL_BUDGETS:
        r = [f for f in correspondence if (f["target_a"], f["target_b"]) == INTERVALS and f["n_primitives"] == n]
        kept = [f for f in r if f["width_ratio"] == 1.]
        raw = [sorted((t for t in rows if t["target"] == name and t["n_primitives"] == n),
                      key=lambda t: t["integrated_mse"]) for name in INTERVALS]
        orders.append(dict(
            n_primitives=n, thin_raw_order=[t["beta"] for t in raw[0]],
            wide_raw_order=[t["beta"] for t in raw[1]],
            learned_practical_pairwise_reversals=sum(f["practical_reversal"] for f in kept),
            learned_complete_practical_reversal=all(f["practical_reversal"] for f in kept),
            learned_complete_raw_reversal=(len({t["integrated_mse"] for t in raw[0]}) == 3 and
                                           len({t["integrated_mse"] for t in raw[1]}) == 3 and
                                           [t["beta"] for t in raw[0]] == [t["beta"] for t in reversed(raw[1])]),
            historical_complete_reversal_ratios=[ratio for ratio in ld.LATTICE_RATIOS
                                                 if all(f["historical_reversal"] for f in r if f["width_ratio"] == ratio)],
        ))
    return rows, gaps, orders


def analyze(data):
    registry = build_registry(data)
    pairs = paired(registry)
    flips = reversals(pairs)
    fixed, correspondence = fixed_comparison(data, registry, flips)
    audit = audit_reliability(data, registry)
    interval_fits, interval_gaps, interval_orders = interval_results(registry, pairs, fixed, correspondence)
    return dict(authoritative_registry=registry, pairwise_comparisons=pairs, ranking_reversals=flips,
                fixed_vs_learned=fixed, fixed_learned_correspondence=correspondence, reliability_audit=audit,
                interval_fits=interval_fits, interval_pairwise=interval_gaps, interval_orderings=interval_orders)


def summarize(tables):
    pairs, flips = (tables[key] for key in ("pairwise_comparisons", "ranking_reversals"))
    audit = tables["reliability_audit"]
    history = [r for r in tables["fixed_learned_correspondence"] if r["historical_reversal"]]
    gained = [r for r in audit if r["stable_gained_at_recovery"]]
    unique_history = {(r["target_a"], r["target_b"], r["n_primitives"], r["left_beta"], r["right_beta"])
                      for r in history if r["covered"]}
    counts = Counter()
    for r in pairs:
        if r["practical_preferred_beta"] is not None:
            counts[r["target"], r["n_primitives"], r["practical_preferred_beta"]] += 1
    return dict(
        integrated_mse_margin=MARGIN, final_registry_count=len(tables["authoritative_registry"]),
        target_budget_settings=len(pairs)//3, pairwise_count=len(pairs),
        pairwise_status_counts=dict(Counter(r["status"] for r in pairs)),
        historical_fixed_reversals=len(history), historical_fixed_contrasts=len(tables["fixed_learned_correspondence"]),
        historical_reversals_covered=sum(r["covered"] for r in history),
        historical_covered_unique_learned_contrasts=len(unique_history),
        historical_correspondence=dict(Counter(r["outcome"] for r in history)),
        historical_same_cap_counts=dict(Counter(
            "reversal" if r["same_cap_practical_reversal"] else "no_practical_reversal"
            if r["same_cap_both_available"] else "unavailable" for r in history)),
        historical_reversal_rows_optimization_sensitive=sum(bool(r["optimization_sensitive"]) for r in history),
        historical_reversal_rows_losing_practical_preference=sum(
            bool(r["learned_loss_of_practical_preference"]) for r in history),
        unique_learned_target_contrasts_covered=sum(r["covered"] for r in flips),
        unique_learned_target_contrasts_unavailable=sum(not r["covered"] for r in flips),
        unique_learned_reversals=sum(bool(r["practical_reversal"]) for r in flips),
        stable_only_reversals=sum(bool(r["practical_reversal"] and r["stable_only"]) for r in flips),
        stable_only_contrasts=sum(bool(r["stable_only"]) for r in flips),
        learned_reversals_with_optimization_sensitivity=sum(bool(r["practical_reversal"] and
                                                                 r["optimization_sensitive"]) for r in flips),
        contrasts_touching_practically_sensitive=sum(bool(r["practical_optimization_sensitive"]) for r in flips),
        learned_reversals_touching_practically_sensitive=sum(bool(r["practical_reversal"] and
                                                                  r["practical_optimization_sensitive"]) for r in flips),
        learned_reversals_excluding_practically_sensitive=sum(bool(r["practical_reversal"] and
                                                                  not r["practical_optimization_sensitive"]) for r in flips),
        practical_wins_against_both={str(b): sum(v == 2 for (*_, beta), v in counts.items() if beta == b)
                                     for b in BETAS},
        raw_lowest_counts={str(b): sum(r["beta"] == b and r["integrated_mse"] == min(
            x["integrated_mse"] for x in tables["authoritative_registry"]
            if (x["target"], x["n_primitives"]) == (r["target"], r["n_primitives"]))
            for r in tables["authoritative_registry"]) for b in BETAS},
        pilot_stable_count=sum(r["pilot_class"] == STABLE for r in audit),
        recovered_stable_count=sum(r["recovery_class"] == STABLE for r in audit),
        final_stable_count=sum(r["final_class"] == STABLE for r in audit),
        recovery_new_stable_rows=len(gained),
        recovery_new_stable_without_n1=sum(r["recovery_class_without_n1_comparison"] == STABLE for r in gained),
        recovery_new_stable_already_with_old_paired_plus_n1=sum(r["original_rule_plus_saved_n1"] == STABLE for r in gained),
        recovery_new_stable_from=dict(Counter(r["pilot_class"] for r in gained)),
        final_optimization_class_counts=dict(Counter(r["final_class"] for r in audit)),
    )


def scientific_report(tables, summary):
    flips = tables["ranking_reversals"]
    lines = [
        "# Stage 6B.3 — Developmental ranking-reversal analysis", "",
        f"The final numerical closure supports {summary['final_registry_count']} saved incumbents. "
        "All comparisons use achieved integrated MSE for the saved, bounded 1D models. Numerical resolution "
        "establishes the sign of sufficiently large gaps between saved fits. Optimization reliability "
        "remains a separate assessment of the explored search.", "",
        "## Do practical preferences survive learned geometry?", "",
        f"Among {summary['unique_learned_target_contrasts_covered']} covered unique contrasts, "
        f"{summary['unique_learned_reversals']} exhibit opposite practical preferences. "
        f"The empirically stable subset contains {summary['stable_only_reversals']} reversals out of "
        f"{summary['stable_only_contrasts']} eligible contrasts. Excluding any contrast that touches practical "
        f"optimization uncertainty leaves {summary['learned_reversals_excluding_practically_sensitive']} reversals. "
        f"{summary['learned_reversals_with_optimization_sensitivity']} reversals touch at least one optimization-sensitive fit, "
        f"including {summary['learned_reversals_touching_practically_sensitive']} that touch practical uncertainty.", "",
        "| Target contrast | Covered | Reversals | Stable reversals | Reversing budgets |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for first, second in CONTRASTS:
        matches = [r for r in flips if (r["target_a"], r["target_b"]) == (first, second)]
        found = [r for r in matches if r["practical_reversal"]]
        budgets = ", ".join(str(n) for n in sorted({r["n_primitives"] for r in found})) or "—"
        lines.append(f"| {first} / {second} | {sum(r['covered'] for r in matches)} | {len(found)} | "
                     f"{sum(r['stable_only'] for r in found)} | {budgets} |")
    lines += ["", "## Which kernel is preferred?", "",
              "| Kernel | Lowest achieved MSE (ties included) | Practical preference over both alternatives |",
              "| --- | ---: | ---: |"]
    for beta in BETAS:
        lines.append(f"| β={beta} | {summary['raw_lowest_counts'][str(beta)]} | "
                     f"{summary['practical_wins_against_both'][str(beta)]} |")
    n = summary["target_budget_settings"]
    raw_all = [str(b) for b in BETAS if summary["raw_lowest_counts"][str(b)] == n]
    practical_all = [str(b) for b in BETAS if summary["practical_wins_against_both"][str(b)] == n]
    budget_changes = []
    for name in NAMES:
        settings = [r for r in tables["pairwise_comparisons"] if r["target"] == name]
        decisive = {r["practical_preferred_beta"] for r in settings if r["practical_preferred_beta"] is not None
                    and sum(q["n_primitives"] == r["n_primitives"] and
                            q["practical_preferred_beta"] == r["practical_preferred_beta"] for q in settings) == 2}
        if len(decisive) > 1:
            budget_changes.append(name)
    lines += [
        "", f"Across all {n} matched settings, the betas attaining a lowest achieved error in every setting are "
        f"{', '.join(raw_all) or 'none'}. The betas beating both alternatives by the practical margin in every setting "
        f"are {', '.join(practical_all) or 'none'}. Differences inside the margin are small under this rule. "
        "They do not demonstrate equivalence. The targets with different betas beating both competitors across budgets "
        f"are {', '.join(budget_changes) or 'none'}.", "",
        "## Historical fixed-width correspondence", "",
        f"Stage 6A reproduces {summary['historical_fixed_reversals']}/{summary['historical_fixed_contrasts']} "
        f"practical reversal rows. Of those, {summary['historical_reversals_covered']} have learned coverage, spanning "
        f"{summary['historical_covered_unique_learned_contrasts']} unique learned contrasts. Several historical width ratios "
        "can point to one learned comparison. The correspondence rows therefore count historical comparisons only.", "",
        "| Learned outcome for historical reversal | Historical rows | Unique learned contrasts represented |",
        "| --- | ---: | ---: |",
    ]
    history = [r for r in tables["fixed_learned_correspondence"] if r["historical_reversal"]]
    for outcome in ("persistent", "opposite_reversal", "loss_of_practical_reversal", "numerically_unresolved", "unavailable"):
        rows = [r for r in history if r["outcome"] == outcome]
        unique = {(r["target_a"], r["target_b"], r["n_primitives"], r["left_beta"], r["right_beta"])
                  for r in rows if r["covered"]}
        lines.append(f"| {outcome.replace('_', ' ')} | {len(rows)} | {len(unique) if outcome != 'unavailable' else '—'} |")
    lines += [
        "", "The unique counts in this correspondence table can overlap across outcomes if historical width ratios "
        "favored different directions. The reversal table counts each learned contrast once. The historical unrestricted "
        "fits and the same-cap admissible refits are separate feasible sets. For the historical reversal rows, same-cap "
        f"comparisons give {summary['historical_same_cap_counts'].get('reversal', 0)} practical reversals, "
        f"{summary['historical_same_cap_counts'].get('no_practical_reversal', 0)} without a practical reversal, and "
        f"{summary['historical_same_cap_counts'].get('unavailable', 0)} unavailable. In "
        f"{summary['historical_reversal_rows_losing_practical_preference']} covered historical reversal rows, at least one "
        "learned gap lies wholly inside the practical margin.", "",
        "## Thin and wide intervals", "",
        "| N | Thin raw order | Wide raw order | Practical pairwise reversals | Complete practical reversal |",
        "| ---: | --- | --- | ---: | --- |",
    ]
    for row in tables["interval_orderings"]:
        thin = " < ".join(map(str, row["thin_raw_order"]))
        wide = " < ".join(map(str, row["wide_raw_order"]))
        lines.append(f"| {row['n_primitives']} | {thin} | {wide} | "
                     f"{row['learned_practical_pairwise_reversals']} | {row['learned_complete_practical_reversal']} |")
    n16 = tables["interval_orderings"][-1]
    lines += [
        "", f"At N=16, historical complete reversal widths were {n16['historical_complete_reversal_ratios']}. "
        f"The learned raw orders were {'exactly reversed' if n16['learned_complete_raw_reversal'] else 'not exact reverses'}, "
        f"with {n16['learned_practical_pairwise_reversals']} practically resolved pairwise reversals. "
        "The thin and wide fields differ in foreground area and target variance. The interval tables report "
        "MSE and signed differences divided by the constant-reference variance as a descriptive sensitivity. "
        "The primary verdict uses absolute integrated MSE and the original margin.", "",
        "| N=16 target | β | Integrated MSE | Best same-cap fixed MSE | Learning gain | Reliability |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in tables["interval_fits"]:
        if r["n_primitives"] == 16:
            lines.append(f"| {r['target']} | {r['beta']} | {r['integrated_mse']:.7g} | "
                         f"{r['best_same_cap_fixed_mse']:.7g} | {r['learning_mse_reduction']:.7g} | "
                         f"{r['optimization_classification'].replace('_', ' ')} |")
    lines += [
        "", "## Why the reliability counts changed", "",
        f"Empirically stable counts were {summary['pilot_stable_count']} in the expanded pilot, "
        f"{summary['recovered_stable_count']} after frozen recovery, and {summary['final_stable_count']} in the final registry. "
        f"Of {summary['recovery_new_stable_rows']} newly stable recovery rows, "
        f"{summary['recovery_new_stable_already_with_old_paired_plus_n1']} become stable when the saved N=1 comparison is "
        "added to the original paired diagnostic. "
        f"{summary['recovery_new_stable_without_n1']} still become stable in the recovery counterfactual omitting that comparison.", "",
        "Recovery reruns classification from the saved, numerically admissible candidates and includes the saved N=1 "
        "search as observed coverage. The pilot only refreshed the label from that search when its improvement over the "
        "incumbent cleared the stability threshold. A negligible comparison can therefore move a row from diagnostics "
        "unavailable to empirically stable during recovery, with no new optimization. Numerical reselection can also change "
        "which paired restart supplies the gains or projected gradient. The reliability audit keeps both counterfactuals "
        "and the count of actual Stage 6B.2b attempts for each configuration.", "",
        f"The restricted comparison excluding practical uncertainty omits {summary['contrasts_touching_practically_sensitive']} "
        "covered contrasts. These sensitivities are conditional on observed restart gains. The gains are not certified "
        "optimality bounds, and the restarts are not experimental replicates.", "",
        "## Scope and Stage 6C", "",
        "The restricted one-atom analytical result is a separate statement about its specified domain and dictionary. "
        "The comparisons here are deterministic developmental observations. No independent target replication or "
        "statistical significance is established by these outputs. A Stage 6C replication should freeze the reported "
        "contrasts and margins, use independent target realizations, and retain both null and optimization-sensitive cases. "
        "For intervals, control or stratify foreground area and energy explicitly before interpreting feature width. "
        "Use the stable-only table to prioritize comparisons supported by the current optimization diagnostics.", "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("closure", "targeted", "recovery", "pilot", "stage6a", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    data, sources = read_inputs({k: v for k, v in vars(args).items() if k != "output"})
    tables = analyze(data)
    summary = summarize(tables) | {"source_artifacts": sources}
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output, tables, summary, stem="stage6b3_summary", write_notes=False)
    (args.output/"scientific_report.md").write_text(scientific_report(tables, summary), encoding="utf-8")
    from .plot_stage6b3 import plot_all
    plot_all(tables, args.output)
    print(f"Registry {summary['final_registry_count']} | settings {summary['target_budget_settings']} | "
          f"kernel pairs {summary['pairwise_count']}")
    print(f"Fixed reversals {summary['historical_fixed_reversals']}/{summary['historical_fixed_contrasts']} | "
          f"covered historical rows {summary['historical_reversals_covered']} | "
          f"unique learned reversals {summary['unique_learned_reversals']}/{summary['unique_learned_target_contrasts_covered']} | "
          f"stable-only {summary['stable_only_reversals']}/{summary['stable_only_contrasts']}")
    print(f"Stable classifications {summary['pilot_stable_count']} -> {summary['recovered_stable_count']} "
          f"-> {summary['final_stable_count']} | report {args.output/'scientific_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
