#!/usr/bin/env python3
"""Stage 3E Gate B: instrument train.training on an in-memory synthetic scene."""

import argparse
from copy import deepcopy
import math
from pathlib import Path
import random
from types import SimpleNamespace
from unittest.mock import patch

import torch

from gpu_training_path_validation import BETAS, SEED, run_report, runtime, training_fixture

ITERATIONS, TOPOLOGY_ITERATION = 8, 4
GROUPS = dict(xyz="_xyz", f_dc="_features_dc", f_rest="_features_rest", opacity="_opacity",
              scaling="_scaling", rotation="_rotation")


def topology_counts(event):
    operations = event["operations"]
    return dict(cloned=sum(op["added"] for op in operations if op["phase"] == "clone"),
                split_children=sum(op["added"] for op in operations if op["phase"] == "split"),
                split_parents=sum(op["removed"] for op in operations if op["phase"] == "split"),
                pruned=sum(op["removed"] for op in operations if op["phase"] == "final_prune"))


def passed_topology(event, updates):
    counts = topology_counts(event)
    return (
        counts["cloned"] + counts["split_children"] > 0 and counts["pruned"] > 0
        and event["after"] == event["before"] + counts["cloned"] + counts["split_children"]
        - counts["split_parents"] - counts["pruned"]
        and any(update["iteration"] > event["iteration"] and update["changed"] for update in updates)
    )


def require(condition, reason):
    if not bool(condition):
        raise RuntimeError(reason)


def finite(value, name):
    require(torch.isfinite(value).all(), f"Nonfinite {name}")


def initialize_fixture_model(model, tensors, cameras, extent, device):
    """Supply the model state that Scene normally sets via create_from_pcd."""
    for attr, value in tensors.items():
        setattr(model, attr, torch.nn.Parameter(value.to(device=device).clone().contiguous()))
    model.spatial_lr_scale = extent
    model.max_radii2D = torch.zeros(len(model.get_xyz), device=device)
    model.exposure_mapping = {camera.image_name: index for index, camera in enumerate(cameras)}
    require(len(model.exposure_mapping) == len(cameras), "Duplicate fixture camera names")
    model.pretrained_exposures = None
    exposure = torch.eye(3, 4, dtype=model.get_xyz.dtype, device=device)
    model._exposure = torch.nn.Parameter(exposure.unsqueeze(0).repeat(len(cameras), 1, 1))


def check_exposure(model, camera_name, iteration):
    exposure = model.get_exposure
    require(exposure.shape == (len(model.exposure_mapping), 3, 4), "Invalid exposure shape")
    require(model.pretrained_exposures is None, "Expected trainable exposure initialization")
    finite(exposure, "exposure parameters")
    finite(model.get_exposure_from_name(camera_name), "camera exposure")
    group, = model.exposure_optimizer.param_groups
    param, = group["params"]
    require(param is exposure and param.requires_grad, "Stale exposure optimizer parameter")
    lr = group["lr"]
    require(math.isfinite(lr) and lr == model.exposure_scheduler_args(iteration),
            "Exposure learning rate was not scheduled")
    return float(lr)


def check_model(model, require_state=False, require_grads=False, *, allow_unit_opacity=False):
    count = len(model.get_xyz)
    require(count > 0, "All primitives were removed")
    optimizer = model.optimizer
    require({group["name"] for group in optimizer.param_groups} == GROUPS.keys(), "Unexpected Adam groups")
    active = set()
    for group in optimizer.param_groups:
        param, = group["params"]
        name = group["name"]
        require(param is getattr(model, GROUPS[name]) and len(param) == count, f"Stale parameter {name}")
        active.add(param)
        finite(param, name)
        if require_grads:
            require(param.grad is not None and param.grad.shape == param.shape, f"Missing gradient {name}")
            finite(param.grad, f"gradient {name}")
        state = optimizer.state.get(param)
        if require_state:
            require(state is not None, f"Missing Adam state {name}")
        if state:
            for moment in ("exp_avg", "exp_avg_sq"):
                require(state[moment].shape == param.shape, f"Stale {moment} shape for {name}")
                finite(state[moment], moment)
            finite(state["step"], f"Adam step {name}")
    require(set(optimizer.state) <= active, "Orphaned Adam state")
    for name in ("xyz_gradient_accum", "denom", "max_radii2D"):
        buffer = getattr(model, name)
        require(len(buffer) == count and (buffer >= 0).all(), f"Invalid densification buffer {name}")
        finite(buffer, name)
    require((model.get_scaling > 0).all(), "Invalid scales")
    finite(model.get_scaling, "activated scales")
    opacity = model.get_opacity
    upper = opacity <= 1 if allow_unit_opacity else opacity < 1
    require(((opacity > 0) & upper).all(), "Invalid opacities")
    require(torch.allclose(model.get_rotation.norm(dim=1), torch.ones_like(model.get_opacity[:, 0]),
                           atol=1e-6, rtol=1e-6), "Invalid normalized quaternions")


def run_training(train, beta):
    random.seed(SEED)
    torch.manual_seed(SEED)
    options = argparse.ArgumentParser()
    opt_group = train.OptimizationParams(options)
    pipe_group = train.PipelineParams(options)
    args = options.parse_args([])
    for key, value in dict(iterations=ITERATIONS, densify_from_iter=0, densify_until_iter=5,
                           densification_interval=TOPOLOGY_ITERATION, densify_grad_threshold=1e-8,
                           percent_dense=.1, kernel_beta=beta).items():
        setattr(args, key, value)
    opt, pipe = opt_group.extract(args), pipe_group.extract(args)
    dataset = SimpleNamespace(sh_degree=3, white_background=False, train_test_exp=False)
    cameras = []
    for index in (0, 1):
        settings, _, target, _ = training_fixture(index)
        cameras.append(SimpleNamespace(
            image_name=f"fixture_{index}", image_width=settings["image_width"], image_height=settings["image_height"],
            FoVx=2*math.atan(settings["tanfovx"]), FoVy=2*math.atan(settings["tanfovy"]),
            world_view_transform=settings["viewmatrix"].cuda(), full_proj_transform=settings["projmatrix"].cuda(),
            camera_center=settings["campos"].cuda(), original_image=target.cuda(), alpha_mask=None,
            depth_reliable=False,
        ))
    _, initial, _, _ = training_fixture(0)
    initial["log_scales"][0] = torch.tensor([.07, .08, .06]).log()
    fields = dict(_xyz="means3D", _scaling="log_scales", _rotation="quaternion", _opacity="opacity_logits")
    tensors = {attr: initial[key] for attr, key in fields.items()}
    tensors.update(_features_dc=initial["shs"][:, :1], _features_rest=initial["shs"][:, 1:])
    # One deliberately subthreshold splat exercises the ordinary opacity prune.
    for attr, tensor in list(tensors.items()):
        tensors[attr] = torch.cat((tensor, tensor[:1]), dim=0)
    tensors["_opacity"][-1, 0] = torch.tensor(.001).logit()

    log = dict(beta=beta, optimizer=vars(opt).copy(), steps=[], events=[], adam_updates=[], passed=False)
    original_render = train.render
    model_class = train.GaussianModel
    current = {}

    class MonitoredModel(model_class):
        def training_setup(self, training_args):
            super().training_setup(training_args)
            self.optimizer.register_step_pre_hook(self.record_before_step)
            self.optimizer.register_step_post_hook(self.record_after_step)

        def record_before_step(self, optimizer, args, kwargs):
            current["before_update"] = self._xyz.detach().clone()

        def record_after_step(self, optimizer, args, kwargs):
            check_model(self, require_state=True)
            log["adam_updates"].append(dict(iteration=current["iteration"],
                                            changed=not torch.equal(self._xyz, current["before_update"])))

        def densify_and_prune(self, *args, **kwargs):
            check_model(self, require_state=True)
            require((self.denom > 0).any() and (self.xyz_gradient_accum > 0).any(),
                    "Scheduled growth has no accumulated screen-space gradient")
            event = dict(iteration=current["iteration"], before=len(self.get_xyz),
                         gradient_sum=self.xyz_gradient_accum.sum().item(), observations=int(self.denom.sum()),
                         operations=[])
            current["event"], current["phase"] = event, "final_prune"
            log["events"].append(event)
            super().densify_and_prune(*args, **kwargs)
            event["after"] = len(self.get_xyz)
            event["counts"] = topology_counts(event)
            check_model(self, require_state=True)

        def densify_and_clone(self, *args):
            current["phase"] = "clone"
            super().densify_and_clone(*args)
            current["phase"] = "final_prune"

        def densify_and_split(self, *args):
            current["phase"] = "split"
            super().densify_and_split(*args)
            current["phase"] = "final_prune"

        def densification_postfix(self, new_xyz, *args):
            current["event"]["operations"].append(dict(phase=current["phase"], added=len(new_xyz), removed=0))
            super().densification_postfix(new_xyz, *args)

        def prune_points(self, mask):
            current["event"]["operations"].append(dict(phase=current["phase"], added=0, removed=int(mask.sum())))
            super().prune_points(mask)

    class FixtureScene:
        cameras_extent = 1.

        def __init__(self, dataset, model):
            self.gaussians = model
            current["model"] = model
            initialize_fixture_model(model, tensors, cameras, self.cameras_extent, "cuda")
            # Standard short training would stay at degree zero. Start
            # here at degree 3 to cover the later SH path within eight steps.
            model.active_sh_degree = 3

        def getTrainCameras(self):
            return cameras

    def monitor_render(camera, *args, **kwargs):
        result = original_render(camera, *args, **kwargs)
        current["render"], current["camera"] = result, camera.image_name
        return result

    def monitor_backward(_writer, iteration, _l1, loss, *_):
        current["iteration"] = iteration
        model, result = current["model"], current["render"]
        finite(loss, "loss")
        check_model(model, require_grads=True)
        for key in ("render", "depth"):
            finite(result[key], key)
        require(((result["render"] >= 0) & (result["render"] <= 1)).all() and
                (result["radii"] > 0).any(), "Invalid RGB or no visible primitive")
        screen = result["viewspace_points"].grad
        require(screen is not None and screen.shape == model.get_xyz.shape, "Missing screen gradient")
        finite(screen, "screen gradient")
        log["steps"].append(dict(iteration=iteration, loss=loss.item(), camera=current["camera"],
                                 primitives=len(model.get_xyz), screen_gradient_norm=screen.norm().item(),
                                 exposure_lr=check_exposure(model, current["camera"], iteration)))

    try:
        with patch.multiple(train, GaussianModel=MonitoredModel, Scene=FixtureScene, render=monitor_render,
                            training_report=monitor_backward, prepare_output_and_logger=lambda _: None), \
                patch.object(train.network_gui, "try_connect", lambda: None):
            train.training(dataset, opt, pipe, [], [], [], None, -1)
        require(len(log["steps"]) == ITERATIONS and len(log["adam_updates"]) == ITERATIONS - 1,
                "Training did not complete its bounded schedule")
        require(len(log["events"]) == 1 and passed_topology(log["events"][0], log["adam_updates"]),
                "Expected positive growth, final pruning, and a later changing Adam update")
        log["passed"] = True
    except (RuntimeError, AssertionError) as error:
        log["error"] = str(error)
    return deepcopy(log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rasterizer-dir", type=Path)
    parser.add_argument("--expected-extension-sha256", required=True, help="Hash from the corrected Stage 3B report")
    args = parser.parse_args()
    _, _, provenance = runtime(args.rasterizer_dir, args.expected_extension_sha256)
    import train
    provenance["ssim"] = "fused_ssim" if train.FUSED_SSIM_AVAILABLE else "torch_ssim"
    return run_report(args.output, provenance, (run_training(train, beta) for beta in BETAS))


if __name__ == "__main__":
    raise SystemExit(main())
