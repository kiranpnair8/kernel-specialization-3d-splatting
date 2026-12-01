#!/usr/bin/env python3
"""Launch and summarize the sequential, fixed-beta Room pilot."""

import argparse
from copy import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

from pilot_recovery import (
    IncompleteTraining, archive_partial_attempt, completed_training, restricted_load, trusted_file,
    validate_checkpoint_layout,
)

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
SEED = 42
BETAS = (1, 2, 4)
MILESTONES = (500, 1000, 2000, 3000)
ITERATIONS = 3000
INTERVAL = 100
EXTENSION_SHA256 = "59abe20ade95c27abdbb035a60aca693f1f8b9e1d027ee1400c6ea5c7633639c"
FIELDS = ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity", "_exposure", "max_radii2D")
METRICS = {"psnr", "ssim", "lpips"}


class PilotEndpointReached(Exception):
    """The ordinary milestone checkpoint exists and the next step must not start."""


def stop_at_checkpoint(iteration, endpoint, current, run):
    if endpoint < ITERATIONS and iteration == endpoint + 1:
        if current["iteration"] != endpoint or current["cursor"] != endpoint:
            raise RuntimeError("Endpoint iteration did not complete")
        trusted_file(run, f"chkpnt{endpoint}.pth")
        raise PilotEndpointReached


def camera_plan(names, iterations=ITERATIONS, seed=SEED):
    """Mirror the production without-replacement stack with an isolated RNG."""
    if not names or len(names) != len(set(names)):
        raise ValueError("Expected distinct training camera identities")
    rng = random.Random(seed)
    pool, plan = [], []
    for _ in range(iterations):
        if not pool:
            pool = list(names)
        index = rng.randrange(len(pool))
        plan.append(dict(index=index, pool_size=len(pool), camera=pool.pop(index)))
    return plan


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


class TrainingSamples:
    """Own the pending sample for one training run and its open JSONL stream."""

    def __init__(self, synchronize, clock=perf_counter):
        self.synchronize = synchronize
        self.clock = clock
        self.started = self.pending = self.stream = None

    def begin(self, iteration):
        self.flush()
        if iteration == 1 or iteration % INTERVAL == 0:
            self.synchronize()
            self.started = self.clock()

    def record(self, row):
        if self.stream is None or self.started is None or self.pending is not None:
            raise RuntimeError("Training sample recorded outside its timing window")
        self.pending = row

    def flush(self):
        if self.pending is not None:
            self.synchronize()
            row = dict(self.pending, iteration_wall_ms_including_monitoring=1000 * (self.clock() - self.started))
            self.stream.write(json.dumps(row, allow_nan=False) + "\n")
            self.stream.flush()
            self.pending = self.started = None


def timed_model(base_class, samples, stop_after=None):
    class TimedModel(base_class):
        def update_learning_rate(self, iteration):
            if stop_after is not None:
                stop_after(iteration)
            samples.begin(iteration)
            return super().update_learning_rate(iteration)

    return TimedModel


def execute_training(train, path, samples, training_args, callbacks, *, allow_endpoint=False):
    """Bind the same sample writer to the LR callback for the whole loop."""
    with path.open("x", encoding="utf-8") as stream:
        samples.stream = stream
        try:
            try:
                with patch.multiple(train, **callbacks), patch.object(train.network_gui, "try_connect", lambda: None):
                    train.training(*training_args)
            except PilotEndpointReached:
                if not allow_endpoint:
                    raise
            # Also flush the final iteration, which has no subsequent LR update.
            samples.flush()
        finally:
            samples.stream = None
            samples.started = samples.pending = None


def verify_completed_evaluation(run, manifest, evidence):
    summary = json.loads(trusted_file(run, "summary.json").read_text(encoding="utf-8"))
    for key, expected in dict(initial_sha256=manifest["initial_sha256"],
                              camera_order_sha256=manifest["camera_order_sha256"],
                              extension_sha256=manifest["runtime"]["extension_sha256"],
                              iterations=manifest.get("iterations", ITERATIONS)).items():
        if summary.get(key) != expected:
            raise ValueError(f"{run}: existing evaluation summary differs at {key}")
    name = summary.get("evaluation_directory", "evaluation")
    if name not in ("evaluation",) and not (
            Path(name).name == name and name.startswith("evaluation-recovery-")):
        raise ValueError(f"{run}: invalid evaluation directory name")
    evaluations = summary["evaluation"]
    if [entry["iteration"] for entry in evaluations] != list(manifest.get("milestones", MILESTONES)):
        raise ValueError(f"{run}: incomplete evaluation milestones")
    views = {"train": manifest["train_metric_views"],
             "heldout": [camera["name"] for camera in manifest["heldout_cameras"]]}
    for entry in evaluations:
        iteration = entry["iteration"]
        checkpoint = trusted_file(run, f"chkpnt{iteration}.pth")
        if (entry["restored"] is not True or entry["primitives"] != evidence["milestone_counts"][iteration]
                or entry["checkpoint_sha256"] != file_digest(checkpoint)):
            raise ValueError(f"{run}: checkpoint evidence differs at iteration {iteration}")
        for split, expected_views in views.items():
            path = Path(name) / f"iter{iteration}" / split
            rows = json.loads(trusted_file(run, path / "metrics.json").read_text(encoding="utf-8"))
            if not expected_views or [r["camera"] for r in rows] != expected_views or set(entry[split]) != METRICS:
                raise ValueError(f"{run}: evaluation view list or metrics differ at iteration {iteration} {split}")
            for i, row in enumerate(rows):
                expected_file = f"{i:05d}.png"
                if row["file"] != expected_file or not all(math.isfinite(row[k]) for k in METRICS):
                    raise ValueError(f"{run}: invalid per-view record at iteration {iteration} {split}")
                trusted_file(run, path / expected_file)
            if not all(math.isclose(entry[split][k], sum(r[k] for r in rows) / len(rows), rel_tol=1e-12, abs_tol=1e-12)
                       for k in METRICS):
                raise ValueError(f"{run}: aggregate metrics differ at iteration {iteration} {split}")
    return summary


def compare(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    endpoint = manifest.get("iterations", ITERATIONS)
    milestones = manifest.get("milestones", MILESTONES)
    plan = root / "shared/camera_order.json"
    expected_order = [row["camera"] for row in json.loads(plan.read_text(encoding="utf-8"))]
    if file_digest(plan) != manifest["camera_order_sha256"] or len(expected_order) != endpoint:
        raise ValueError("The shared camera plan does not match the manifest")
    rows = []
    for beta in BETAS:
        path = root / f"beta{beta}" / "summary.json"
        if not path.is_file():
            rows.append(dict(beta=beta, status="incomplete"))
            continue
        run = json.loads(path.read_text(encoding="utf-8"))
        observed_order = json.loads((path.parent / "camera_order.json").read_text(encoding="utf-8"))
        evaluations = run.get("evaluation", [])
        valid = (run.get("initial_sha256") == manifest["initial_sha256"]
                 and observed_order == expected_order
                 and run.get("camera_order_sha256") == manifest["camera_order_sha256"]
                 and run.get("extension_sha256") == manifest["runtime"]["extension_sha256"]
                 and run.get("iterations") == endpoint
                 and [row["iteration"] for row in evaluations] == list(milestones)
                 and all(row["restored"] and row["primitives"] > 0 and all(
                         set(row[split]) == METRICS and all(math.isfinite(v) for v in row[split].values())
                         for split in ("train", "heldout"))
                         for row in evaluations))
        rows.append(dict(run, beta=beta, status="passed" if valid else "failed"))
    return dict(status="passed" if all(r["status"] == "passed" for r in rows) else "incomplete_or_failed",
                interpretation="Feasibility only", runs=rows)


def tensor_digest(torch, value):
    digest = hashlib.sha256()

    def visit(item):
        if torch.is_tensor(item):
            tensor = item.detach().cpu().contiguous()
            digest.update(repr((tuple(tensor.shape), str(tensor.dtype))).encode())
            digest.update(tensor.numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item):
                visit(key)
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(f"sequence:{len(item)}".encode())
            for leaf in item:
                visit(leaf)
        else:
            digest.update(repr(item).encode() + b"\0")

    visit(value)
    return digest.hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_protocol(reference, candidate):
    keys = ("dataset", "ply_sha256", "initial_sha256", "training_cameras", "heldout_cameras",
            "train_metric_views", "optimizer", "pipeline", "ssim")
    for key in keys:
        if reference[key] != candidate[key]:
            raise ValueError(f"Controlled seed protocol differs at {key}")
    settings = [{k: v for k, v in record["dataset_options"].items() if k != "model_path"}
                for record in (reference, candidate)]
    if settings[0] != settings[1]:
        raise ValueError("Controlled seed dataset options differ")
    for key in ("extension_sha256", "pytorch", "cuda", "gpu"):
        if reference["runtime"][key] != candidate["runtime"][key]:
            raise ValueError(f"Controlled seed runtime differs at {key}")


def train_pilot(args):
    sys.path.insert(0, str(EXP / "tests"))
    from gpu_training_path_validation import runtime
    from gpu_bounded_training_smoke import check_model, finite, require, topology_counts
    rasterize, _, provenance = runtime(args.rasterizer_dir, EXTENSION_SHA256)
    provenance.update(python_executable=sys.executable, python_version=sys.version,
                      conda_prefix=os.environ.get("CONDA_PREFIX"), slurm_job_id=os.environ.get("SLURM_JOB_ID"))
    import torch
    import train
    from torchvision.utils import save_image
    from lpipsPyTorch.modules.lpips import LPIPS
    from utils.image_utils import psnr
    from pilot_opacity import gpu_boundary_probe, opacity_report, persist, saturation_count

    def seed_all():
        import numpy as np
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    root = args.output.resolve()
    seed, endpoint = args.seed, args.endpoint
    milestones = MILESTONES if endpoint == ITERATIONS else (endpoint,)
    dataset_path = args.dataset.resolve()
    require(not root.is_relative_to(dataset_path)
            and (args.reference_run is None or not root.is_relative_to(args.reference_run.resolve())),
            "Output must be outside the dataset and seed-42 reference run")
    ply = dataset_path / "sparse/0/points3D.ply"
    require(ply.is_file() and (dataset_path / "images").is_dir(),
            "Prepared Room images and existing sparse/0/points3D.ply are required")
    partial = set()
    evaluated = set()
    if args.recover:
        previous = json.loads(trusted_file(root, "manifest.json").read_text(encoding="utf-8"))
        recorded_plan = json.loads(trusted_file(root, "shared/camera_order.json").read_text(encoding="utf-8"))
        require(previous["seed"] == seed and previous["iterations"] == endpoint
                and len(recorded_plan) == endpoint, "Recovery seed or endpoint differs from the shared plan")
        if seed == SEED:
            require((root / "beta1").is_dir() and not (root / "beta1").is_symlink(),
                    "Seed-42 recovery requires the existing beta=1 directory")
        require(file_digest(root / "shared/camera_order.json") == previous["camera_order_sha256"],
                "Saved camera plan hash mismatch")
        require(previous["runtime"]["extension_sha256"] == EXTENSION_SHA256,
                "Training manifest has the wrong CUDA binary hash")
        recovered = {}
        for beta in BETAS:
            run = root / f"beta{beta}"
            if run.exists():
                require(run.is_dir() and not run.is_symlink(), f"Invalid beta run directory: {run}")
                try:
                    recovered[beta] = completed_training(run, recorded_plan, endpoint, milestones, INTERVAL)
                except IncompleteTraining as error:
                    if (seed == SEED and beta == 1) or (run / "summary.json").exists():
                        raise
                    partial.add(beta)
                    print(f"Found incomplete beta={beta} attempt: {error}", flush=True)
                    continue
                print(f"Verified saved beta={beta} training evidence; opacity {recovered[beta]['opacity']}", flush=True)
                if (run / "summary.json").exists():
                    verify_completed_evaluation(run, previous, recovered[beta])
                    evaluated.add(beta)
    else:
        root.mkdir(parents=True, exist_ok=False)
        recovered = {}
    parser = argparse.ArgumentParser()
    mp, op, pp = train.ModelParams(parser), train.OptimizationParams(parser), train.PipelineParams(parser)
    options = parser.parse_args(["-s", str(dataset_path), "-m", str(root / "shared"),
                                 "--eval", "-r", "1", "--data_device", "cpu",
                                 "--iterations", str(ITERATIONS)])
    dataset, opt = mp.extract(options), op.extract(options)
    seed_all()
    base_class, render = train.GaussianModel, train.render
    original = base_class(dataset.sh_degree, opt.optimizer_type)
    if args.recover:
        with tempfile.TemporaryDirectory(prefix="exp5-room-recovery-") as scratch:
            temporary_dataset = copy(dataset)
            temporary_dataset.model_path = scratch
            scene = train.Scene(temporary_dataset, original, shuffle=False)
    else:
        Path(dataset.model_path).mkdir()
        scene = train.Scene(dataset, original, shuffle=False)
    train_cams, test_cams = scene.getTrainCameras(), scene.getTestCameras()
    require(len(test_cams) == 39 and bool(train_cams), "Unexpected Room camera split")
    require(not ({c.image_name for c in train_cams} & {c.image_name for c in test_cams}), "Split overlap")
    require(all(not c.depth_reliable for c in train_cams), "Pilot expects RGB-only supervision")
    original.training_setup(opt)
    check_model(original)
    initial = {name: getattr(original, name).detach().cpu().clone() for name in FIELDS}
    exposure_mapping = dict(original.exposure_mapping)
    extent = scene.cameras_extent
    initial_hash = tensor_digest(torch, [initial, exposure_mapping, extent])
    plan = camera_plan([c.image_name for c in train_cams], iterations=endpoint, seed=seed)
    if args.recover:
        require(plan == recorded_plan, "Current dataset does not reproduce the saved camera plan")
        shared = restricted_load(trusted_file(root, "shared/initial.pt"), map_location="cpu")
        initial, exposure_mapping, extent = shared["tensors"], shared["exposure_mapping"], shared["extent"]
        initial_hash = tensor_digest(torch, [initial, exposure_mapping, extent])
        require(initial_hash == previous["initial_sha256"], "Shared initialization hash mismatch")
    else:
        torch.save(dict(tensors=initial, exposure_mapping=exposure_mapping, extent=extent), root / "shared/initial.pt")
        write_json(root / "shared/camera_order.json", plan)
    order_hash = file_digest(root / "shared/camera_order.json")

    def camera_records(cameras):
        return [dict(name=c.image_name, width=c.image_width, height=c.image_height,
                     world_view=c.world_view_transform.tolist(), projection=c.full_proj_transform.tolist(),
                     rgb_sha256=tensor_digest(torch, c.original_image)) for c in cameras]

    train_eval = [train_cams[i * len(train_cams) // min(12, len(train_cams))]
                  for i in range(min(12, len(train_cams)))]
    manifest = dict(seed=seed, dataset=str(dataset_path), dataset_images=str((dataset_path / "images").resolve()),
                    ply_sha256=file_digest(ply), initial_sha256=initial_hash, camera_order_sha256=order_hash,
                    training_cameras=camera_records(train_cams), heldout_cameras=camera_records(test_cams),
                    train_metric_views=[c.image_name for c in train_eval], iterations=endpoint,
                    milestones=milestones, optimizer=vars(opt), dataset_options=vars(dataset),
                    pipeline=vars(pp.extract(options)), ssim="fused" if train.FUSED_SSIM_AVAILABLE else "torch",
                    runtime=provenance)
    if args.reference_run:
        reference = json.loads((args.reference_run / "manifest.json").read_text(encoding="utf-8"))
        require(reference["seed"] == SEED and 2000 in reference["milestones"]
                and compare(args.reference_run)["status"] == "passed", "Expected the completed seed-42 pilot")
        verify_model_protocol(reference, json.loads(json.dumps(manifest)))
    if args.recover:
        canonical = json.loads(json.dumps(manifest))
        for key in previous:
            if key != "runtime":
                require(previous[key] == canonical[key], f"Recovery manifest differs at {key}")
        for key in ("pytorch", "cuda", "gpu"):
            require(previous["runtime"][key] == provenance[key], f"Recovery runtime differs at {key}")
    else:
        write_json(root / "manifest.json", manifest)
    boundary_evidence = [gpu_boundary_probe(rasterize, original, beta) for beta in BETAS]
    if not args.recover:
        write_json(root / "opacity_boundary_preflight.json", boundary_evidence)
    require(all(row["passed"] for row in boundary_evidence), "CUDA opacity boundary preflight failed")
    del original
    scene.gaussians = None
    lpips = LPIPS("vgg", "0.1").eval()
    background = torch.zeros(3, device="cuda")

    def replay(model):
        for name, value in initial.items():
            value = value.cuda().clone()
            setattr(model, name, value if name == "max_radii2D" else torch.nn.Parameter(value))
        model.exposure_mapping = dict(exposure_mapping)
        model.pretrained_exposures = None
        model.spatial_lr_scale = extent

    def distribution(values):
        if not values.numel():
            return None
        values = values.detach().float().flatten()
        finite(values, "measurement")
        return dict(zip(("min", "p10", "median", "p90", "max"),
                        values.quantile(values.new_tensor([0, .1, .5, .9, 1])).tolist()))

    for beta in BETAS:
        seed_all()
        torch.cuda.empty_cache()
        run = root / f"beta{beta}"
        is_recovered = beta in recovered
        if beta in evaluated:
            print(f"Verified beta={beta} evaluation; preserving it without reevaluation", flush=True)
            continue
        if not is_recovered:
            if beta in partial:
                try:
                    completed_training(run, plan, endpoint, milestones, INTERVAL)
                except IncompleteTraining as error:
                    archived = archive_partial_attempt(root, beta, error, allow_beta1=seed != SEED)
                else:
                    raise RuntimeError(f"beta={beta} completed after recovery preflight. Rerun recovery.")
                print(f"Archived beta={beta} attempt at {archived}; restarting from iteration zero", flush=True)
            run.mkdir()
        dataset.model_path = str(run)
        options.kernel_beta = beta
        pipe = pp.extract(options)
        # Keep the measured end-to-end training wall clock separate from evaluation.
        events, resets, actual_order = [], [], []
        current = dict(iteration=0, cursor=0)
        samples = TrainingSamples(torch.cuda.synchronize)
        opacity_log = run / ("recovery_opacity_diagnostics.jsonl" if is_recovered else "opacity_diagnostics.jsonl")

        def diagnose(model, iteration, phase, reason):
            persist(opacity_log, opacity_report(model, beta, iteration, phase, reason))

        def validate_model(model, phase, *, sample=False, **kwargs):
            try:
                ones = saturation_count(model, boundary_probe_passed=True)
                check_model(model, allow_unit_opacity=True, **kwargs)
            except RuntimeError as error:
                diagnose(model, current["iteration"], phase, str(error))
                raise
            if sample or ones != current.get("last_saturation_count", 0):
                diagnose(model, current["iteration"], phase, "sample" if sample else "saturation_count_changed")
            current["last_saturation_count"] = ones

        def stop_after(iteration):
            stop_at_checkpoint(iteration, endpoint, current, run)

        class PilotModel(timed_model(base_class, samples, stop_after)):
            def densify_and_prune(self, *values):
                validate_model(self, "before_densify", require_state=True)
                event = dict(iteration=current["iteration"], before=len(self.get_xyz), operations=[],
                             size_based=values[3] is not None)
                current.update(event=event, phase="final_prune")
                super().densify_and_prune(*values)
                event.update(after=len(self.get_xyz), counts=topology_counts(event))
                validate_model(self, "after_densify", require_state=True)
                events.append(event)

            def densify_and_clone(self, *values):
                current["phase"] = "clone"
                super().densify_and_clone(*values)
                current["phase"] = "final_prune"

            def densify_and_split(self, *values):
                current["phase"] = "split"
                super().densify_and_split(*values)
                current["phase"] = "final_prune"

            def densification_postfix(self, new_xyz, *values):
                current["event"]["operations"].append(dict(phase=current["phase"], added=len(new_xyz), removed=0))
                super().densification_postfix(new_xyz, *values)

            def prune_points(self, mask):
                current["event"]["operations"].append(dict(phase=current["phase"], added=0, removed=int(mask.sum())))
                super().prune_points(mask)

            def reset_opacity(self):
                validate_model(self, "before_opacity_reset", sample=True, require_state=True)
                before = self.get_opacity.detach()
                super().reset_opacity()
                validate_model(self, "after_opacity_reset", sample=True, require_state=True)
                changed = int((self.get_opacity != before).sum())
                resets.append(dict(iteration=current["iteration"], changed=changed))

        def scene_factory(_dataset, model):
            replay(model)
            actual_hash = tensor_digest(torch, [{name: getattr(model, name) for name in FIELDS},
                                                 model.exposure_mapping, model.spatial_lr_scale])
            require(actual_hash == initial_hash, "Shared initialization mismatch")
            copy_scene = copy(scene)
            copy_scene.gaussians, copy_scene.model_path = model, str(run)
            return copy_scene

        def choose_camera(low, high):
            row = plan[current["cursor"]]
            require(low == 0 and high + 1 == row["pool_size"], "Camera stack diverged")
            return row["index"]

        def record_render(camera, *values, **kwargs):
            expected = plan[current["cursor"]]["camera"]
            require(camera.image_name == expected, f"Camera mismatch: expected {expected}")
            current["cursor"] += 1
            actual_order.append(camera.image_name)
            # Catch unsafe endpoints introduced by the previous Adam step
            # before the next renderer call reads them.
            model = values[0]
            try:
                saturation_count(model, boundary_probe_passed=True)
            except RuntimeError as error:
                diagnose(model, current["cursor"], "before_render", str(error))
                raise
            image = render(camera, *values, **kwargs)
            current["render"] = image
            return image

        def record_step(_writer, iteration, l1, loss, _loss_fn, elapsed, _tests, stage_scene, *_):
            current["iteration"] = iteration
            result, model = current["render"], stage_scene.gaussians
            require(current["cursor"] == iteration, "Unexpected number of renders")
            screen = result["viewspace_points"].grad
            try:
                finite(loss, "training loss")
                finite(result["render"], "render")
                finite(result["depth"], "inverse depth")
                require(screen is not None, "Missing screen gradient")
                finite(screen, "screen gradients")
            except RuntimeError as error:
                diagnose(model, iteration, "after_backward", str(error))
                raise
            validate_model(model, "after_backward", sample=iteration == 1 or iteration % INTERVAL == 0,
                           require_grads=True)
            if iteration == 1 or iteration % INTERVAL == 0:
                torch.cuda.synchronize()
                radii = result["radii"][result["radii"] > 0]
                dssim = (loss.item() - (1-opt.lambda_dssim)*l1.item())/opt.lambda_dssim
                row = dict(iteration=iteration, camera=actual_order[-1], loss=loss.item(), l1=l1.item(),
                           dssim=dssim, ssim=1-dssim,
                           depth_loss=0., primitives=len(model.get_xyz), visible=len(radii),
                           render_backward_ms=elapsed, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved(), opacity=distribution(model.get_opacity),
                           scale=distribution(model.get_scaling), screen_xy_norm=distribution(screen[:, :2].norm(dim=1)),
                           radii=distribution(radii), radius_square_work_proxy=int((2*radii.long()+1).square().sum()),
                           finite=True)
                samples.record(row)

        if not is_recovered:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            execute_training(
                train, run / "training.jsonl", samples,
                (dataset, opt, pipe, [], [], list(milestones), None, -1),
                dict(Scene=scene_factory, GaussianModel=PilotModel, randint=choose_camera,
                     render=record_render, training_report=record_step, prepare_output_and_logger=lambda _: None),
                allow_endpoint=endpoint < ITERATIONS,
            )
            torch.cuda.synchronize()
            training_sec = perf_counter() - start
            peak = torch.cuda.max_memory_allocated()
            require(actual_order == [r["camera"] for r in plan], "Incomplete camera order")
            write_json(run / "camera_order.json", actual_order)
            write_json(run / "topology.json", dict(events=events, opacity_resets=resets))
            require([r["iteration"] for r in events] == list(range(600, endpoint+1, 100)),
                    "Unexpected densification schedule")
            require([r["iteration"] for r in resets] == list(range(3000, endpoint+1, 3000))
                    and not any(r["size_based"] for r in events),
                    "Unexpected reset or size-based pruning schedule")
        else:
            evidence = recovered[beta]
            events, resets = evidence["events"], evidence["resets"]
            training_sec, peak = None, evidence["sampled_peak_allocated_bytes"]
        current.clear()

        evaluations = []
        eval_root = run / "evaluation"
        if is_recovered and eval_root.exists():
            eval_root = Path(tempfile.mkdtemp(prefix="evaluation-recovery-", dir=run))
        lpips.cuda()
        for iteration in milestones:
            start = perf_counter()
            checkpoint = trusted_file(run, f"chkpnt{iteration}.pth")
            # These checkpoints were created locally by the vendored training loop.
            saved, saved_iteration = restricted_load(checkpoint)
            count = validate_checkpoint_layout(saved, saved_iteration, iteration, dataset.sh_degree, extent)
            if iteration == endpoint:
                require(count == events[-1]["after"], "Final checkpoint primitive count mismatch")
            if is_recovered:
                require(count == evidence["milestone_counts"][iteration],
                        f"Checkpoint primitive count disagrees with iteration {iteration} telemetry")
            model = base_class(dataset.sh_degree, opt.optimizer_type)
            replay(model)  # exposure table is not part of upstream capture()
            model.restore(saved, opt)
            current["iteration"] = iteration
            validate_model(model, "restored_checkpoint", sample=True, require_state=True)
            require(saved_iteration == iteration and tensor_digest(torch, model.capture()) ==
                    tensor_digest(torch, saved), "Checkpoint roundtrip mismatch")
            score = {}
            for split, cameras in (("train", train_eval), ("heldout", test_cams)):
                directory = eval_root / f"iter{iteration}" / split
                directory.mkdir(parents=True)
                per_view = []
                with torch.no_grad():
                    for index, camera in enumerate(cameras):
                        image = render(camera, model, pipe, background)["render"]
                        target = camera.original_image.cuda()[0:3]
                        values = dict(psnr=psnr(image[None], target[None]).item(),
                                      ssim=train.ssim(image, target).item(),
                                      lpips=lpips(image[None], target[None]).mean().item())
                        require(all(math.isfinite(v) for v in values.values()), "Nonfinite evaluation metric")
                        filename = f"{index:05d}.png"
                        save_image(image, directory / filename)
                        per_view.append(dict(camera=camera.image_name, file=filename, **values))
                write_json(directory / "metrics.json", per_view)
                score[split] = {key: sum(row[key] for row in per_view)/len(per_view) for key in values}
            torch.cuda.synchronize()
            evaluations.append(dict(iteration=iteration, restored=True, primitives=len(model.get_xyz),
                                    evaluation_sec=perf_counter()-start, checkpoint_sha256=file_digest(checkpoint), **score))
            del model, saved
        lpips.cpu()
        write_json(run / "summary.json", dict(iterations=endpoint, initial_sha256=initial_hash,
                                             extension_sha256=EXTENSION_SHA256, camera_order_sha256=order_hash,
                                             training_sec_including_monitoring_and_checkpoints=training_sec,
                                             peak_training_allocated_bytes=peak if not is_recovered else None,
                                             sampled_peak_training_allocated_bytes=peak if is_recovered else None,
                                             recovered_training=is_recovered, evaluation_directory=eval_root.name,
                                             recovery_runtime=provenance if is_recovered else None,
                                             recovered_opacity=recovered[beta]["opacity"] if is_recovered else None,
                                             evaluation=evaluations,
                                             topology_events=len(events), opacity_resets=resets))
        print(f"beta={beta} evaluation complete (reused training: {is_recovered})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=REPO / "datasets/mipnerf360/room")
    parser.add_argument("--rasterizer-dir", type=Path)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--endpoint", type=int, choices=(2000, 3000), default=3000)
    parser.add_argument("--reference-run", type=Path)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--recover", action="store_true", help="Recover the existing locally generated pilot")
    args = parser.parse_args()
    if not args.report_only and (args.seed, args.endpoint) != (42, 3000) and not (
            args.seed in (43, 44) and args.endpoint == 2000 and args.reference_run):
        parser.error("New controlled seeds 43/44 require --endpoint 2000 and --reference-run")
    if args.recover and args.report_only:
        parser.error("--recover and --report-only are mutually exclusive")
    if (args.output / "comparison.json").exists():
        parser.error("comparison.json already exists. Preserve it separately before running this command.")
    if not args.report_only:
        train_pilot(args)
    report = compare(args.output)
    write_json(args.output / "comparison.json", report)
    print(f"{report['status']} | {args.output / 'comparison.json'}")
    for run in report["runs"]:
        if run["status"] == "passed":
            final = run["evaluation"][-1]
            print(f"beta={run['beta']}: {final['primitives']} primitives, held-out {final['heldout']}")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
