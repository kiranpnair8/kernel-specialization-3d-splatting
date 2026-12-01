#!/usr/bin/env python3
"""Audit historical, corrected, and focused gradient JSON reports on CPU."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

FAILURES = {"fail", "cusp_fail", "nonfinite"}
PRIMARY_FIXTURE = "n1_cam1_scale_rotation_sh_aa0"
FOCUSED_ALIASES = {
    "aa_compensation_cov3D_precomp": "n1_cam0_precomputed_rgb_aa1",
    "aa_compensation_scales": "n1_cam1_scale_rotation_sh_aa1",
}


def index_report(report, *, focused=False):
    index = defaultdict(list)
    for case in report["cases"]:
        name = case["case"]
        if focused and name == "scale_modifier_1.12" and case.get("scale_modifier") == 1.12:
            name = "nonunit_scale_modifier"
        if focused:
            name = FOCUSED_ALIASES.get(name, name)
        for row in case["comparisons"]:
            key = (case["beta"], name, row["parameter"], tuple(row["index"]), row["objective"])
            index[key].append(dict(row, report_case=case["case"]))
    return index


def boundary(row):
    sides = [row.get("minus_boundary"), row.get("plus_boundary")]
    if any(side and any(side.values()) for side in sides):
        return True
    return False if all(side is not None for side in sides) else None


def finite(value):
    return isinstance(value, (float, int)) and math.isfinite(value)


def annotate(row):
    left, right = row.get("left_slope"), row.get("right_slope")
    minus, plus = row.get("actual_minus"), row.get("actual_plus")
    result = dict(row, boundary_observed=boundary(row))
    result["one_sided_gap"] = abs(left - right) if finite(left) and finite(right) else None
    result["collapsed_scalar_endpoint"] = (
        minus == 0 or plus == 0 if minus is not None and plus is not None else None
    )
    result["relative_realized_span_error"] = (
        (plus - minus) / (2 * row["step"]) - 1
        if finite(minus) and finite(plus) and row.get("step") else None
    )
    # Stage 3D cannot infer output quantization from reduced losses alone.
    return result


def convergence(rows):
    ordered = sorted(rows, key=lambda row: row["step"], reverse=True)
    pairs = []
    for large, small in zip(ordered, ordered[1:]):
        numerical = large.get("numerical"), small.get("numerical")
        errors = large.get("absolute_error"), small.get("absolute_error")
        pairs.append({
            "steps": [large["step"], small["step"]],
            "numerical_change": numerical[1] - numerical[0] if all(map(finite, numerical)) else None,
            "absolute_error_change": errors[1] - errors[0] if all(map(finite, errors)) else None,
            "both_masks_stable": boundary(large) is False and boundary(small) is False,
        })
    return pairs


def reference_coverage(index):
    groups = defaultdict(Counter)
    for key, rows in index.items():
        for row in rows:
            groups[key[:3] + (key[4],)][
                "primary_rows" if row["primary"] else "secondary_rows"
            ] += 1
            if row.get("reference_comparison") is None or not finite(row.get("reference")):
                continue
            groups[key[:3] + (key[4],)]["rows_with_reference"] += 1
            if row["primary"]:
                groups[key[:3] + (key[4],)]["primary_reference_rows"] += 1
                groups[key[:3] + (key[4],)]["primary_reference_disagreements"] += int(
                    not row["reference_comparison"]["close"]
                )
    return [dict(beta=k[0], case=k[1], parameter=k[2], objective=k[3], **counts)
            for k, counts in sorted(groups.items())]


def classify(key, failure):
    if boundary(failure) is True:
        return "rasterization boundary effects", "This failed row records a sampled boundary transition."
    if failure["parameter"] != "screen_ndc" and annotate(failure)["collapsed_scalar_endpoint"] is True:
        return ("confirmed numerical precision limitations",
                "At least one requested perturbation rounded to zero. The secant cannot validate this gradient.")
    if key[:3] == (1, "center", "screen_ndc"):
        left, right = failure.get("left_slope"), failure.get("right_slope")
        analytical = failure.get("analytical")
        if (boundary(failure) is False and all(map(finite, (left, right, analytical)))
                and left * right < 0 and abs(analytical) <= 3e-4):
            return ("expected nondifferentiability",
                    "Opposite one-sided slopes and near-zero analytical gradient are consistent with the cusp. "
                    "The original strict symmetric-gradient verdict still failed.")
    return "unresolved discrepancies", "The saved rows alone do not independently establish a cause."


def evidence(failure, focused_rows):
    reference = [r for r in focused_rows if finite(r.get("reference")) and r.get("reference_comparison") is not None]
    # Reference support is strongest when its CUDA analytical value also
    # reproduces the failing report's value under the unchanged strict budget.
    analytical = failure.get("analytical")
    consistent = [r for r in reference if finite(analytical) and finite(r.get("analytical"))
                  and abs(r["analytical"] - analytical) <= 3e-4 + 1e-2 * abs(analytical)]
    return {
        "reference_available_for_probe": bool(reference),
        "reference_agrees_and_reproduces_analytical": any(r["reference_comparison"]["close"] for r in consistent),
        "reference_disagreement_and_reproduces_analytical": any(not r["reference_comparison"]["close"] for r in consistent),
        "stable_focused_steps": [r["step"] for r in focused_rows if boundary(r) is False and finite(r.get("numerical"))],
    }


def audit(historical, corrected, focused):
    old, new = index_report(historical), index_report(corrected)
    sweep = index_report(focused, focused=True)
    remaining = []
    for key, rows in new.items():
        focused_rows = sweep.get(key, [])
        for failure in rows:
            if failure["status"] not in FAILURES:
                continue
            category, rationale = classify(key, failure)
            same_step = [r for r in focused_rows if r["step"] == failure["step"]]
            # Matching by probe establishes coverage. Analytical equality
            # is a separate check to expose drift between reported builds.
            remaining.append({
                "beta": key[0], "case": key[1], "parameter": key[2], "index": key[3],
                "objective": key[4], "classification": category, "rationale": rationale,
                "corrected_failure": annotate(failure),
                "historical_rows": [annotate(r) for r in old.get(key, [])],
                "corrected_rows": [annotate(r) for r in rows],
                "focused_rows": [annotate(r) for r in focused_rows],
                "corrected_convergence": convergence(rows), "focused_convergence": convergence(focused_rows),
                "focused_same_step_analytical_deltas": [
                    r["analytical"] - failure["analytical"] for r in same_step
                    if finite(r.get("analytical")) and finite(failure.get("analytical"))
                ],
                "evidence": evidence(failure, focused_rows),
            })
    coverage = reference_coverage(index_report(focused))
    training_counts = defaultdict(Counter)
    for key, rows in new.items():
        if key[1] == PRIMARY_FIXTURE:
            training_counts[str(key[0])].update(r["status"] for r in rows if r["primary"])
    historical_transitions = defaultdict(Counter)
    for key, rows in old.items():
        for row in rows:
            if not row["primary"] or row["status"] not in FAILURES:
                continue
            current = [r for r in new.get(key, []) if r["primary"]]
            if len(current) != 1:
                status = "missing_or_ambiguous_primary"
            elif current[0]["step"] != row["step"]:
                status = "changed_primary_step"
            else:
                status = current[0]["status"]
            historical_transitions[(key[0], key[1], key[2])][status] += 1
    statuses = {label: dict(Counter(r["status"] for rows in index.values() for r in rows if r["primary"]))
                for label, index in (("historical", old), ("corrected", new), ("focused", sweep))}
    return {
        "recorded_verdicts": {k: v.get("status") for k, v in
                              (("historical", historical), ("corrected", corrected), ("focused", focused))},
        "primary_status_counts": statuses,
        "failure_classification_counts": {name: sum(r["classification"] == name for r in remaining) for name in (
            "confirmed numerical precision limitations", "rasterization boundary effects",
            "expected nondifferentiability", "inherited backward approximations",
            "confirmed mathematical defects", "unresolved discrepancies")},
        "remaining_failures": remaining,
        "failures_with_reference_probe": sum(r["evidence"]["reference_available_for_probe"] for r in remaining),
        "historical_failed_primary_transitions": [
            dict(beta=k[0], case=k[1], parameter=k[2], corrected_counts=dict(counts))
            for k, counts in sorted(historical_transitions.items())
        ],
        "reference_coverage": coverage,
        "historical_primary_exact_center": [annotate(r) | {"beta": key[0]} for key, rows in old.items()
                                            if key[1:3] == ("center", "screen_ndc")
                                            for r in rows if r["primary"]],
        "training_like_single_fixture": {
            "name": PRIMARY_FIXTURE, "primary_counts_by_beta": dict(training_counts),
            "note": "Single splat only. This fixture cannot validate overlap, densification or pruning.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("historical", "corrected", "focused", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    payloads, sources = {}, {}
    for name in ("historical", "corrected", "focused"):
        path = getattr(args, name)
        if not path.is_file():
            parser.error(f"Missing {name} report: {path}")
        raw = path.read_bytes()
        payloads[name] = json.loads(raw)
        sources[name] = dict(path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest(),
                             revision=payloads[name].get("revision"), extension_sha256=payloads[name].get("extension_sha256"))
    result = audit(**payloads)
    result["sources"] = sources
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print("Recorded verdicts:", result["recorded_verdicts"])
    print("Remaining failed rows:", result["failure_classification_counts"])
    print("Failures with a matching reference probe:", result["failures_with_reference_probe"])
    print("Primary reference rows / disagreements:", *(
        sum(group.get(key, 0) for group in result["reference_coverage"])
        for key in ("primary_reference_rows", "primary_reference_disagreements")
    ))
    print("Training-like single fixture:", result["training_like_single_fixture"]["primary_counts_by_beta"])
    print(args.output)


if __name__ == "__main__":
    main()
