#!/usr/bin/env python3
"""CPU analysis of the completed controlled Room pilot and its saved PNGs."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image

from room_pilot import BETAS, INTERVAL, ITERATIONS, MILESTONES, compare, file_digest, verify_completed_evaluation, write_json
from pilot_recovery import completed_training, rows, trusted_file

SCALES = (1, 16, 32, 64)
TIES = (0., 1e-5, 5e-5)
METRICS = ("psnr", "ssim", "lpips")
COLORS = [(0, 114, 178), (230, 159, 0), (204, 121, 167), (210, 210, 210)]
ERROR_VMAX = .25
BOOTSTRAP_SEED = 2027


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, records):
    keys = list(dict.fromkeys(key for row in records for key in row))
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)


def original_rgb(path, width, height, expected_hash):
    with Image.open(path) as image:
        pixels = np.asarray(image.resize((width, height)))
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4) or pixels.dtype != np.uint8:
        raise ValueError(f"Expected the pilot loader's 8-bit RGB input: {path}")
    gt = pixels[:, :, :3].astype(np.float32) / np.float32(255)
    chw = np.ascontiguousarray(gt.transpose(2, 0, 1))
    digest = hashlib.sha256(repr((chw.shape, "torch.float32")).encode())
    digest.update(chw.tobytes())
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"Ground truth differs from the training manifest: {path}")
    return gt


def units(error, patch):
    """Nonoverlapping units with truncated border cells and exact pixel areas."""
    h, w, _ = error.shape
    if patch == 1:
        return error, np.ones((h, w), dtype=np.int32)
    y, x = np.arange(0, h, patch), np.arange(0, w, patch)
    area = np.diff(np.r_[y, h])[:, None] * np.diff(np.r_[x, w])
    sums = np.add.reduceat(np.add.reduceat(error, y, axis=0, dtype=np.float64), x, axis=1)
    return sums / area[:, :, None], area


def winner_labels(cost, tolerance):
    # Compare best and runner up. A gap equal to the tolerance is a tie.
    best = cost.argmin(axis=-1)
    ordered = np.partition(cost, 1, axis=-1)
    return np.where(ordered[..., 1] - ordered[..., 0] <= tolerance, 3, best)


def oracle_and_individual(cost, area):
    population = area.sum()
    individual = (cost * area[..., None]).sum(axis=(0, 1), dtype=np.float64) / population
    oracle = (cost.min(axis=-1) * area).sum(dtype=np.float64) / population
    return individual, float(oracle)


def ci(values, sample_indices):
    means = np.asarray(values, dtype=np.float64)[sample_indices].mean(axis=1)
    return [float(value) for value in np.percentile(means, (2.5, 97.5))]


def relative_gain(individual, oracle):
    return np.divide(100 * (individual - oracle), individual,
                     out=np.full_like(individual, np.nan), where=individual > 0)


def finite_or_none(number):
    return float(number) if np.isfinite(number) else None


def description(values):
    values = np.asarray(values)
    return dict(mean=float(np.mean(values)), median=float(np.median(values)),
                p10=float(np.quantile(values, .1)), p90=float(np.quantile(values, .9)))


def eval_directory(run, summary, iteration):
    name = summary.get("evaluation_directory", "evaluation")
    if Path(name).name != name or not (name == "evaluation" or name.startswith("evaluation-recovery-")):
        raise ValueError(f"Invalid evaluation path: {name}")
    return run / name / f"iter{iteration}" / "heldout"


def validated_runs(root, manifest):
    comparison_path = trusted_file(root, "comparison.json")
    if read_json(comparison_path)["status"] != "passed" or compare(root)["status"] != "passed":
        raise ValueError("Expected a completed three-beta pilot")
    plan = read_json(trusted_file(root, "shared/camera_order.json"))
    result = {}
    for beta in BETAS:
        run = root / f"beta{beta}"
        evidence = completed_training(run, plan, manifest.get("iterations", ITERATIONS),
                                      manifest.get("milestones", MILESTONES), INTERVAL)
        result[beta] = verify_completed_evaluation(run, manifest, evidence)
    return result


def analyze_views(root, out, manifest, summaries, images, sample_indices, plt):
    cameras = manifest["heldout_cameras"]
    if len(cameras) != 39 or len({r["name"] for r in cameras}) != 39:
        raise ValueError("Expected 39 distinct held-out views")
    directories = [eval_directory(root / f"beta{beta}", summaries[beta], 2000) for beta in BETAS]
    metric_rows = [read_json(directory / "metrics.json") for directory in directories]
    metric_records, delta_records, winner_records, local_records = [], [], [], []
    for index, camera in enumerate(cameras):
        name = camera["name"]
        values = [table[index] for table in metric_rows]
        if any(row["camera"] != name for row in values):
            raise ValueError(f"Camera identity mismatch at view {index}")
        path = (images / name).resolve()
        if not path.is_relative_to(images):
            raise ValueError(f"Ground-truth path escapes image root: {name}")
        gt = original_rgb(path, camera["width"], camera["height"], camera["rgb_sha256"])
        renders, absolute, errors = [], [], []
        view_dir = out / "maps" / f"{index:05d}"
        view_dir.mkdir(parents=True)
        for beta, directory, row in zip(BETAS, directories, values):
            with Image.open(directory / row["file"]) as image:
                pixels = np.asarray(image)
            if pixels.shape != gt.shape or pixels.dtype != np.uint8:
                raise ValueError(f"Unexpected PNG layout for beta={beta}, camera={name}")
            prediction = pixels.astype(np.float32) / np.float32(255)
            renders.append(prediction)
            diff = prediction - gt
            absolute.append(np.abs(diff).mean(axis=2))
            errors.append(np.square(diff).mean(axis=2))
            np.save(view_dir / f"absolute_rgb_mean_beta{beta}.npy", absolute[-1], allow_pickle=False)
            plt.imsave(view_dir / f"absolute_error_beta{beta}.png", absolute[-1], cmap="magma", vmin=0, vmax=ERROR_VMAX)
            metric_records.append(dict(camera=name, beta=beta, **{key: row[key] for key in METRICS}))
        for metric in METRICS:
            vals = np.array([row[metric] for row in values])
            costs = vals if metric == "lpips" else -vals
            label = int(winner_labels(costs, 0.))
            winner_records.append(dict(camera=name, metric=metric, winner="tie" if label == 3 else BETAS[label]))
            for a, b in itertools.combinations(range(3), 2):
                delta_records.append(dict(camera=name, metric=metric, left=BETAS[a], right=BETAS[b],
                                          delta=float(vals[a] - vals[b])))
        error = np.stack(errors, axis=2)
        representative = {}
        for patch in SCALES:
            cost, area = units(error, patch)
            individual, oracle = oracle_and_individual(cost, area)
            for tolerance in TIES:
                labels = winner_labels(cost, tolerance)
                # Repeat the grid to native resolution, then trim truncated edge units.
                expanded = labels if patch == 1 else labels.repeat(patch, 0).repeat(patch, 1)[:gt.shape[0], :gt.shape[1]]
                palette = Image.fromarray(expanded.astype(np.uint8))
                palette.putpalette(np.array(COLORS, dtype=np.uint8).flatten().tolist())
                palette.save(view_dir / f"winner_p{patch}_tau{tolerance:g}.png")
                if tolerance == 1e-5 and patch == 32:
                    representative["winner"] = np.asarray(COLORS)[expanded]
                frequencies = np.bincount(labels.ravel(), minlength=4) / labels.size
                weighted = np.bincount(labels.ravel(), weights=area.ravel(), minlength=4) / area.sum()
                record = dict(camera=name, patch=patch, tie_mse=tolerance, units=int(labels.size),
                              pixels=int(area.sum()), oracle_mse=oracle)
                for label, fraction, pixel_fraction in zip((*BETAS, "tie"), frequencies, weighted):
                    record[f"unit_fraction_{label}"] = float(fraction)
                    record[f"area_fraction_{label}"] = float(pixel_fraction)
                for j, beta in enumerate(BETAS):
                    record[f"mse_{beta}"] = float(individual[j])
                    record[f"oracle_gain_pct_{beta}"] = finite_or_none(relative_gain(individual, oracle)[j])
                local_records.append(record)
        if index in (0, 19, 38):
            representative_figure(plt, out / f"example_{index:05d}.png", name, gt, renders, absolute,
                                  representative["winner"])
        print(f"Analyzed held-out view {index + 1}/{len(cameras)}: {name}", flush=True)
    write_csv(out / "heldout_per_view_metrics.csv", metric_records)
    write_csv(out / "heldout_paired_deltas.csv", delta_records)
    write_csv(out / "heldout_view_winners.csv", winner_records)
    write_csv(out / "local_per_view.csv", local_records)
    paired = []
    for metric in METRICS:
        for a, b in itertools.combinations(BETAS, 2):
            values = [r["delta"] for r in delta_records if (r["metric"], r["left"], r["right"]) == (metric, a, b)]
            lower, upper = ci(values, sample_indices)
            paired.append(dict(metric=metric, left=a, right=b, **description(values), ci_low=lower, ci_high=upper))
    write_csv(out / "heldout_paired_summary.csv", paired)
    scene = aggregate_local(local_records, sample_indices)
    write_csv(out / "local_scene_summary.csv", scene)
    plot_sensitivity(plt, out, scene)
    win_summary = []
    for metric in METRICS:
        relevant = [r["winner"] for r in winner_records if r["metric"] == metric]
        for label in (*BETAS, "tie"):
            won = np.array([winner == label for winner in relevant])
            lo, hi = ci(won, sample_indices)
            win_summary.append(dict(metric=metric, winner=label, views=int(won.sum()), fraction=float(won.mean()),
                                    ci_low=lo, ci_high=hi))
    write_csv(out / "heldout_view_winner_summary.csv", win_summary)
    return dict(paired=paired, local=scene, winners=win_summary)


def aggregate_local(records, sample_indices):
    output = []
    for patch, tolerance in itertools.product(SCALES, TIES):
        group = [r for r in records if r["patch"] == patch and r["tie_mse"] == tolerance]
        row = dict(patch=patch, tie_mse=tolerance, views=len(group), units=sum(r["units"] for r in group))
        oracle = np.array([r["oracle_mse"] for r in group])
        row["oracle_mse"] = float(oracle.mean())
        row["oracle_psnr_from_scene_mse"] = finite_or_none(-10 * np.log10(oracle.mean())) if oracle.mean() else None
        for label in (*BETAS, "tie"):
            for prefix in ("unit_fraction", "area_fraction"):
                key = f"{prefix}_{label}"
                values = [r[key] for r in group]
                row[key] = float(np.mean(values))
                row[key + "_ci_low"], row[key + "_ci_high"] = ci(values, sample_indices)
        for beta in BETAS:
            individual = np.array([r[f"mse_{beta}"] for r in group])
            per_view_gains = relative_gain(individual, oracle)
            finite_gains = per_view_gains[np.isfinite(per_view_gains)]
            row[f"mse_{beta}"] = float(individual.mean())
            row[f"oracle_gain_pct_{beta}"] = finite_or_none(relative_gain(individual.mean(), oracle.mean()))
            row[f"oracle_abs_reduction_vs_{beta}"] = float(np.mean(individual-oracle))
            lower, upper = ci(individual-oracle, sample_indices)
            row[f"oracle_abs_reduction_vs_{beta}_ci_low"] = lower
            row[f"oracle_abs_reduction_vs_{beta}_ci_high"] = upper
            draws = relative_gain(individual[sample_indices].mean(axis=1), oracle[sample_indices].mean(axis=1))
            valid = draws[np.isfinite(draws)]
            lower, upper = map(float, np.percentile(valid, (2.5, 97.5))) if valid.size else (None, None)
            row[f"oracle_gain_pct_{beta}_ci_low"], row[f"oracle_gain_pct_{beta}_ci_high"] = lower, upper
            row[f"oracle_gain_pct_{beta}_valid_bootstrap_draws"] = int(valid.size)
            row.update({f"per_view_gain_pct_{beta}_{key}": value
                        for key, value in description(finite_gains).items()} if finite_gains.size else {})
        output.append(row)
    return output


def plot_sensitivity(plt, out, records):
    fig, axes = plt.subplots(2, len(TIES), figsize=(10.5, 5), sharex=True, layout="constrained")
    for col, tolerance in enumerate(TIES):
        data = [r for r in records if r["tie_mse"] == tolerance]
        for label, color in zip((*BETAS, "tie"), COLORS):
            axes[0, col].plot(SCALES, [r[f"area_fraction_{label}"] for r in data], "o-",
                              color=np.asarray(color)/255, label="Tie" if label == "tie" else f"β={label}")
            if label != "tie":
                axes[1, col].plot(SCALES, [r[f"oracle_gain_pct_{label}"] for r in data], "o-",
                                  color=np.asarray(color)/255)
        axes[0, col].set_title(f"τ = {tolerance:g}")
        axes[1, col].set(xticks=SCALES, xlabel="Patch size (pixels)")
    axes[0, 0].set_ylabel("Winner area fraction")
    axes[1, 0].set_ylabel("Oracle MSE reduction (%)")
    axes[0, -1].legend(frameon=False)
    fig.savefig(out / "local_sensitivity.pdf")
    plt.close(fig)


def representative_figure(plt, output, camera, gt, renders, absolute, winner):
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(2, 4, figsize=(11, 5.9), layout="constrained")
    for ax, image, title in zip(axes[0], [gt, *renders], ["GT", *[f"β={b}" for b in BETAS]]):
        ax.imshow(image)
        ax.set_title(title)
    axes[1, 0].imshow(winner)
    axes[1, 0].set_title("p32 winner, τ=1e−5")
    axes[1, 0].legend(handles=[Patch(color=np.array(c)/255, label=label)
                               for c, label in zip(COLORS, ("β=1", "β=2", "β=4", "Tie"))],
                      loc="upper center", bbox_to_anchor=(.5, .02), ncol=2, frameon=False, fontsize=8)
    for ax, image, beta in zip(axes[1, 1:], absolute, BETAS):
        artist = ax.imshow(image, cmap="magma", vmin=0, vmax=ERROR_VMAX)
        ax.set_title(f"β={beta} absolute error")
    for ax in axes.flat:
        ax.axis("off")
    fig.colorbar(artist, ax=list(axes[1, 1:]), orientation="horizontal", shrink=.75, label="Mean absolute RGB error")
    fig.suptitle(f"{camera} · iteration 2000")
    fig.savefig(output, dpi=210)
    plt.close(fig)


def analyze_telemetry(root, out, summaries, plt, checkpoint_opacity=False):
    training, topology, opacity, quality, resource, reset = [], [], [], [], [], []
    for beta in BETAS:
        run = root / f"beta{beta}"
        for item in rows(run / "training.jsonl"):
            record = dict(beta=beta)
            for key, value in item.items():
                if isinstance(value, dict):
                    record.update({f"{key}_{stat}": number for stat, number in value.items()})
                else:
                    record[key] = value
            training.append(record)
        log = read_json(run / "topology.json")
        topology.extend(dict(beta=beta, iteration=r["iteration"], before=r["before"], after=r["after"], **r["counts"])
                        for r in log["events"])
        opacity_rows = rows(run / "opacity_diagnostics.jsonl")
        for row in opacity_rows:
            opacity.append(dict(beta=beta, iteration=row["iteration"], phase=row["phase"], primitives=row["primitives"],
                                exact_one_fraction=row["one_fraction"], exact_zero_fraction=row["zero_fraction"],
                                **{f"activated_{k}": row["activated"][k] for k in ("min", "max")},
                                **row["activated"]["quantiles"]))
        pre, post = [[row for row in opacity_rows if (row["iteration"], row["phase"]) == (3000, phase)]
                     for phase in ("before_opacity_reset", "after_opacity_reset")]
        if len(pre) != 1 or len(post) != 1 or len(log["opacity_resets"]) != 1:
            raise ValueError(f"Missing unique final opacity-reset evidence for beta={beta}")
        rec = dict(beta=beta, changed=log["opacity_resets"][0]["changed"], primitives=pre[0]["primitives"],
                   pre=pre[0]["activated"], post=post[0]["activated"])
        rec["changed_fraction"] = rec["changed"] / rec["primitives"]
        if checkpoint_opacity:
            import torch
            from pilot_recovery import restricted_load, validate_checkpoint_layout
            saved, iteration = restricted_load(trusted_file(run, "chkpnt3000.pth"), map_location="cpu")
            count = validate_checkpoint_layout(saved, iteration, 3000, 3, saved[-1])
            activated = saved[6].detach().sigmoid().flatten()
            if count != rec["primitives"] or not torch.isfinite(saved[6]).all():
                raise ValueError(f"Invalid final checkpoint opacity for beta={beta}")
            rec["checkpoint_cpu"] = dict(count=count, min=activated.min().item(), max=activated.max().item(),
                                         median=activated.median().item(), near_cap_fraction=(activated >= .00999).float().mean().item())
            del saved
        reset.append(rec)
        summary = summaries[beta]
        for row in summary["evaluation"]:
            quality.append(dict(beta=beta, iteration=row["iteration"], primitives=row["primitives"], **row["heldout"]))
        resource.append(dict(beta=beta, recovered=bool(summary.get("recovered_training")),
                             measured_training_seconds=summary.get("training_sec_including_monitoring_and_checkpoints")
                             if beta != 1 else None,
                             measured_peak_training_allocated_bytes=summary.get("peak_training_allocated_bytes"),
                             sampled_peak_training_allocated_bytes=summary.get("sampled_peak_training_allocated_bytes"),
                             evaluation_seconds=sum(r["evaluation_sec"] for r in summary["evaluation"])))
    for name, data in (("training_telemetry", training), ("topology_events", topology),
                       ("opacity_telemetry", opacity), ("quality_vs_primitives", quality), ("resources", resource)):
        write_csv(out / f"{name}.csv", data)
    write_csv(out / "reset_summary.csv", [{**{k: r[k] for k in ("beta", "changed", "primitives", "changed_fraction")},
                                         **{f"{phase}_{stat}": r[phase][stat] for phase in ("pre", "post")
                                            for stat in ("min", "max")},
                                         "pre_median": r["pre"]["quantiles"]["p50"],
                                         "post_median": r["post"]["quantiles"]["p50"]} for r in reset])
    plot_telemetry(plt, out, training, quality)
    totals = [
        dict(beta=beta, **{key: sum(r[key] for r in topology if r["beta"] == beta)
                          for key in ("cloned", "split_children", "split_parents", "pruned")})
        for beta in BETAS
    ]
    return dict(reset=reset, resources=resource, quality=quality, topology_totals=totals)


def plot_telemetry(plt, out, training, quality):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    fields = [("primitives", "Primitives"), ("opacity_median", "Median opacity"), ("scale_median", "Median scale"),
              ("screen_xy_norm_median", "Median screen gradient"), ("radii_median", "Median visible radius"),
              ("radius_square_work_proxy", "Square-radius workload proxy")]
    for beta, color in zip(BETAS, COLORS):
        data = [r for r in training if r["beta"] == beta]
        for ax, (key, label) in zip(axes.flat, fields):
            ax.plot([r["iteration"] for r in data], [r.get(key) for r in data], label=f"β={beta}",
                    color=np.array(color)/255)
            ax.set(xlabel="Iteration", ylabel=label)
    axes[0, 0].legend(frameon=False)
    fig.savefig(out / "training_telemetry.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained")
    for ax, metric in zip(axes, METRICS):
        for beta, color in zip(BETAS, COLORS):
            data = [r for r in quality if r["beta"] == beta]
            pre = [r for r in data if r["iteration"] != 3000]
            end = data[-1]
            rgb = np.array(color)/255
            ax.plot([r["primitives"] for r in pre], [r[metric] for r in pre], "o-", color=rgb, label=f"β={beta}")
            ax.scatter(end["primitives"], end[metric], facecolor="none", edgecolor=rgb)
        ax.set(xlabel="Checkpoint primitive count", ylabel=metric.upper())
    axes[0].legend(frameon=False)
    fig.suptitle("Held-out quality · open markers denote the post-reset checkpoint")
    fig.savefig(out / "quality_vs_primitives.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--images", type=Path, help="Override the recorded image root if it moved")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--checkpoint-opacity", action="store_true", help="Additionally inspect final logits with CPU PyTorch")
    args = parser.parse_args()
    root, out = args.run.resolve(), args.output.resolve()
    if out.is_relative_to(root) or args.bootstrap < 1:
        parser.error("Use a new output outside the pilot directory and a positive bootstrap count")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    manifest = read_json(trusted_file(root, "manifest.json"))
    summaries = validated_runs(root, manifest)
    images = (args.images or Path(manifest["dataset_images"])).resolve()
    if out.is_relative_to(images) or out.is_relative_to(Path(manifest["dataset"]).resolve()):
        parser.error("Use an output outside the dataset directory")
    out.mkdir(parents=True, exist_ok=False)
    n = len(manifest["heldout_cameras"])
    samples = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(args.bootstrap, n))
    telemetry = analyze_telemetry(root, out, summaries, plt, args.checkpoint_opacity)
    views = analyze_views(root, out, manifest, summaries, images, samples, plt)
    write_json(out / "analysis_summary.json", dict(
        run=str(root), images=str(images), manifest_sha256=file_digest(root / "manifest.json"),
        iteration=2000, bootstrap_seed=BOOTSTRAP_SEED, bootstrap_replicates=args.bootstrap,
        patches=SCALES, tie_thresholds_mse=TIES, absolute_error_display_max=ERROR_VMAX,
        oracle_interpretation="Optimistic ground-truth-informed diagnostic; not deployable",
        telemetry=telemetry, heldout=views,
    ))
    print(out / "analysis_summary.json")


if __name__ == "__main__":
    main()
