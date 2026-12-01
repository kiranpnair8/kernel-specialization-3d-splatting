#!/usr/bin/env python3
"""Compare matched three-model Room oracles across fixed betas and seeds."""

import argparse
import itertools
from pathlib import Path

import numpy as np
from PIL import Image

from analyze_room_pilot import (
    BOOTSTRAP_SEED, SCALES, TIES, ci, description, eval_directory, finite_or_none,
    original_rgb, read_json, relative_gain, units, validated_runs, write_csv,
)
from room_pilot import BETAS, file_digest, verify_model_protocol, write_json

SEEDS = (42, 43, 44)
MODELS = tuple(itertools.product(BETAS, SEEDS))
COMMON = MODELS.index((2, 42))


def model_name(model):
    return f"beta{model[0]}_seed{model[1]}"


def pools():
    within = {f"within_beta{beta}": tuple(MODELS.index((beta, s)) for s in SEEDS) for beta in BETAS}
    cross = {}
    for seeds in itertools.product(SEEDS, repeat=3):
        prefix = "matched" if len(set(seeds)) == 1 else "mixed"
        cross[prefix + "_" + "_".join(map(str, seeds))] = tuple(MODELS.index(pair) for pair in zip(BETAS, seeds))
    return within, cross


def pool_metrics(cost, area, members):
    a, b, c = (cost[..., i] for i in members)
    best = np.minimum(np.minimum(a, b), c)
    mid = np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))
    gap = mid - best
    oracle = (best * area).sum(dtype=np.float64) / area.sum()
    ties = [(float((gap <= threshold).mean()), float((area * (gap <= threshold)).sum() / area.sum()))
            for threshold in TIES]
    return float(oracle), ties


def gain_summary(row, key, oracle, reference, draws):
    row[key] = finite_or_none(relative_gain(reference.mean(), oracle.mean()))
    delta = reference - oracle
    row[key + "_absolute_mse_reduction"] = float(delta.mean())
    row[key + "_absolute_ci_low"], row[key + "_absolute_ci_high"] = ci(delta, draws)
    values = relative_gain(reference[draws].mean(1), oracle[draws].mean(1))
    finite = values[np.isfinite(values)]
    row[key + "_ci_low"], row[key + "_ci_high"] = (
        list(map(float, np.percentile(finite, (2.5, 97.5)))) if finite.size else (None, None)
    )


def source_runs(paths):
    base = read_json(paths[42] / "manifest.json")
    sources = {}
    camera_hashes = set()
    for seed in SEEDS:
        root = paths[seed]
        manifest = read_json(root / "manifest.json")
        expected_end = 3000 if seed == 42 else 2000
        if manifest["seed"] != seed or manifest["iterations"] != expected_end or 2000 not in manifest["milestones"]:
            raise ValueError(f"Unexpected seed or checkpoint schedule: {root}")
        verify_model_protocol(base, manifest)
        camera_hashes.add(manifest["camera_order_sha256"])
        summaries = validated_runs(root, manifest)
        for beta in BETAS:
            summary = summaries[beta]
            check = next(row for row in summary["evaluation"] if row["iteration"] == 2000)
            directory = eval_directory(root / f"beta{beta}", summary, 2000)
            sources[(beta, seed)] = dict(directory=directory, evaluation=check,
                                         views=read_json(directory / "metrics.json"))
    if len(camera_hashes) != len(SEEDS):
        raise ValueError("Expected different camera schedules across seeds")
    if len(base["heldout_cameras"]) != 39:
        raise ValueError("Expected the 39 Room held-out views")
    return base, sources


def calculate_views(cameras, ordered_sources, images):
    within, cross = pools()
    all_pools = within | cross
    n = len(cameras)
    individual = np.zeros((n, len(MODELS)), dtype=np.float64)
    oracles = {patch: {name: np.zeros(n) for name in all_pools} for patch in SCALES}
    tie_rates = []
    for index, camera in enumerate(cameras):
        name = camera["name"]
        path = (images / name).resolve()
        if not path.is_relative_to(images):
            raise ValueError(f"Camera escapes image directory: {name}")
        gt = original_rgb(path, camera["width"], camera["height"], camera["rgb_sha256"])
        error = np.empty((*gt.shape[:2], len(MODELS)), dtype=np.float32)
        for i, source in enumerate(ordered_sources):
            row = source["views"][index]
            if row["camera"] != name:
                raise ValueError(f"View identity mismatch for {model_name(MODELS[i])}, {name}")
            with Image.open(source["directory"] / row["file"]) as image:
                pixels = np.asarray(image)
            if pixels.dtype != np.uint8 or pixels.shape != gt.shape:
                raise ValueError(f"Unexpected PNG layout: {name}")
            error[..., i] = np.square(pixels.astype(np.float32) / np.float32(255) - gt).mean(2)
        individual[index] = error.mean(axis=(0, 1), dtype=np.float64)
        for patch in SCALES:
            cost, area = units(error, patch)
            for name_pool, members in all_pools.items():
                mse, ties = pool_metrics(cost, area, members)
                oracles[patch][name_pool][index] = mse
                tie_rates.extend(dict(view=name, patch=patch, pool=name_pool, tie_mse=tau,
                                      tie_unit_fraction=rate[0], tie_area_fraction=rate[1])
                                 for tau, rate in zip(TIES, ties))
        print(f"Room view {index+1}/{n}: {name}", flush=True)
    return individual, oracles, tie_rates


def summarize(cameras, individual, oracles, primitive_counts, draws):
    within, cross = pools()
    all_pools = within | cross
    names = [c["name"] for c in cameras]
    individual_mean = individual.mean(axis=0)
    common = individual[:, COMMON]
    per_view, summary, contrasts, contrast_views, sensitivity = [], [], [], [], []
    for patch, results in oracles.items():
        rows = {}
        for pool, oracle in results.items():
            indices = all_pools[pool]
            best = min(indices, key=lambda idx: individual_mean[idx])
            benchmark = individual[:, best]
            value = dict(patch=patch, pool=pool, members=";".join(model_name(MODELS[i]) for i in indices),
                         best_individual=model_name(MODELS[best]), best_individual_mse=float(individual_mean[best]),
                         common_gaussian_mse=float(common.mean()), oracle_mse=float(oracle.mean()),
                         oracle_mse_ci_low=ci(oracle, draws)[0], oracle_mse_ci_high=ci(oracle, draws)[1],
                         primitive_count_sum=sum(primitive_counts[i] for i in indices),
                         primitive_count_min=min(primitive_counts[i] for i in indices),
                         primitive_count_max=max(primitive_counts[i] for i in indices),
                         pool_type="within" if pool in within else pool.split("_", 1)[0])
            gain_summary(value, "gain_vs_best_pct", oracle, benchmark, draws)
            gain_summary(value, "gain_vs_common_gaussian_pct", oracle, common, draws)
            rows[pool] = value
            summary.append(value)
            for i, name in enumerate(names):
                per_view.append(dict(view=name, patch=patch, pool=pool, oracle_mse=float(oracle[i]),
                                     best_individual_mse=float(benchmark[i]), common_gaussian_mse=float(common[i]),
                                     gain_vs_best_pct=finite_or_none(relative_gain(benchmark[i], oracle[i])),
                                     gain_vs_common_gaussian_pct=finite_or_none(relative_gain(common[i], oracle[i]))))
        for control in within:
            groups = dict((k, results[k]) for k in cross)
            groups["mean_matched"] = np.mean([results[k] for k in cross if k.startswith("matched")], axis=0)
            groups["mean_all_cross"] = np.mean([results[k] for k in cross], axis=0)
            for label, values in groups.items():
                delta = values - results[control]
                lo, hi = ci(delta, draws)
                contrasts.append(dict(patch=patch, cross=label, within=control, **description(delta),
                                      ci_low=lo, ci_high=hi))
                contrast_views.extend(dict(patch=patch, cross=label, within=control, view=name,
                                           cross_minus_within_mse=float(delta[i])) for i, name in enumerate(names))
            # Predeclared descriptive comparability checks. Use all eligible
            # cross pools and average inside each resampled view.
            for criterion, field in (("quality", "best_individual_mse"), ("capacity", "primitive_count_sum")):
                ref = rows[control][field]
                for tolerance in (.05, .10):
                    eligible = [k for k in cross if abs(rows[k][field] - ref) <= tolerance * ref]
                    row = dict(patch=patch, within=control, criterion=criterion, relative_tolerance=tolerance,
                               eligible_pools=len(eligible), pools=";".join(eligible))
                    if eligible:
                        delta = np.mean([results[k] for k in eligible], axis=0) - results[control]
                        row.update(mean_delta_mse=float(delta.mean()), ci_low=ci(delta, draws)[0],
                                   ci_high=ci(delta, draws)[1])
                    sensitivity.append(row)
    return summary, per_view, contrasts, contrast_views, sensitivity


def aggregate_ties(records, draws):
    groups = {}
    for row in records:
        key = row["patch"], row["pool"], row["tie_mse"]
        groups.setdefault(key, []).append(row)
    result = []
    for (patch, pool, tau), group in groups.items():
        row = dict(patch=patch, pool=pool, tie_mse=tau)
        for field in ("tie_unit_fraction", "tie_area_fraction"):
            values = [r[field] for r in group]
            row[field] = float(np.mean(values))
            row[field + "_ci_low"], row[field + "_ci_high"] = ci(values, draws)
        result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for seed in SEEDS:
        parser.add_argument(f"--seed{seed}", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    paths = {seed: getattr(args, f"seed{seed}").resolve() for seed in SEEDS}
    out = args.output.resolve()
    if args.bootstrap < 1 or any(out.is_relative_to(path) for path in paths.values()):
        parser.error("Use a positive bootstrap count and a fresh output outside all run directories")
    manifest, sources = source_runs(paths)
    images = (args.images or Path(manifest["dataset_images"])).resolve()
    if out.is_relative_to(images) or out.is_relative_to(Path(manifest["dataset"]).resolve()):
        parser.error("Use an output outside the dataset")
    out.mkdir(parents=True, exist_ok=False)
    cameras = manifest["heldout_cameras"]
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(cameras), size=(args.bootstrap, len(cameras)))
    ordered = [sources[m] for m in MODELS]
    individual, oracles, tie_rates = calculate_views(cameras, ordered, images)
    counts = [s["evaluation"]["primitives"] for s in ordered]
    summary, views, contrasts, contrast_views, sensitivity = summarize(cameras, individual, oracles, counts, draws)
    ties = aggregate_ties(tie_rates, draws)
    individuals = [dict(model=model_name(m), primitives=counts[i], png_mse=float(individual[:, i].mean()),
                        **ordered[i]["evaluation"]["heldout"]) for i, m in enumerate(MODELS)]
    individual_views = [dict(view=camera["name"], model=model_name(m), png_mse=float(individual[j, i]))
                        for j, camera in enumerate(cameras) for i, m in enumerate(MODELS)]
    for name, data in (("oracle_summary", summary), ("oracle_per_view", views), ("paired_contrasts", contrasts),
                       ("paired_contrasts_per_view", contrast_views), ("tie_sensitivity", ties),
                       ("ties_per_view", tie_rates), ("quality_capacity_sensitivity", sensitivity),
                       ("individual_models", individuals), ("individual_per_view", individual_views)):
        write_csv(out / f"{name}.csv", data)
    write_json(out / "oracle_summary.json", dict(
        sources={str(seed): dict(path=str(path), manifest_sha256=file_digest(path / "manifest.json"))
                 for seed, path in paths.items()},
        iteration=2000, bootstrap_seed=BOOTSTRAP_SEED, bootstrap_replicates=args.bootstrap,
        models=individuals, oracle=summary, paired_contrasts=contrasts, tie_sensitivity=ties,
        quality_capacity_sensitivity=sensitivity, common_reference=model_name(MODELS[COMMON]),
        interpretation="Optimistic ground-truth oracle; combinations share models and are dependent",
    ))
    print(out / "oracle_summary.json")


if __name__ == "__main__":
    main()
