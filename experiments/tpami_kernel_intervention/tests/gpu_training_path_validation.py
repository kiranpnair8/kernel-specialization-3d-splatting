#!/usr/bin/env python3
"""Stage 3E Gate A: fixed-support autograd for the intended training path."""

import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from gaussian_equivalence import REPO, digest, git, make_fixtures, tensor_metrics
from gaussian_equivalence_worker import load_renderer
from gpu_extended_gradient_validation import boundary_delta, boundary_state
from stage3b_reference import fixed_support_render, projected_terms, radial_alpha

VENDOR = Path(__file__).resolve().parents[1] / "vendor/gaussian-splatting"
BETAS = (1, 2, 4)
SEED = 517
TOLERANCES = {"forward": (5e-6, 2e-5), "probe": (3e-4, 1e-2), "training": (2e-6, 1e-2)}


def training_fixture(camera):
    base = make_fixtures()[("n5_cam0_scale_rotation_rgb_aa0", "n5_cam1_precomputed_sh_aa0")[camera]]
    source = base["inputs"]
    rng = torch.Generator().manual_seed(SEED)
    settings = dict(base["settings"], sh_degree=3, scale_modifier=1., antialiasing=False)
    raw = dict(
        means3D=source["means3D"][:3].clone(),
        log_scales=torch.tensor([[.14, .19, .12], [.13, .17, .21], [.18, .12, .21]]).log(),
        quaternion=torch.tensor([[1., .17, -.24, .19], [.82, -.31, .27, .09], [1.1, .35, .02, -.15]]),
        opacity_logits=torch.tensor([[.55], [.36], [.43]]).logit(),
        shs=(torch.rand(3, 16, 3, generator=rng) - .5) * .22,
        means2D=torch.zeros(3, 3),
    )
    height, width = settings["image_height"], settings["image_width"]
    target = 0.7 + 0.2 * torch.rand((3, height, width), generator=rng)
    return settings, raw, target, (base["rgb_upstream"], base["depth_upstream"])


def activate(raw):
    return dict(means3D=raw["means3D"], means2D=raw["means2D"], scales=raw["log_scales"].exp(),
                rotations=F.normalize(raw["quaternion"], dim=1), opacities=raw["opacity_logits"].sigmoid(),
                shs=raw["shs"])


def inputs_for_case(raw, dtype, device):
    return {name: tensor.to(device=device, dtype=dtype).detach().requires_grad_() for name, tensor in raw.items()}


def runtime(build, expected_extension_sha256):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("A CUDA-enabled PyTorch environment and SM 7.0 GPU are required")
    if build:
        rasterizer, package, extension = load_renderer(build.resolve(), controlled=True)
    else:
        import diff_gaussian_rasterization as rasterizer
        package, extension = Path(rasterizer.__file__), Path(rasterizer._C.__file__)
        if "kernel_beta" not in rasterizer.GaussianRasterizationSettings._fields:
            raise RuntimeError(f"Expected the controlled renderer at {package}")
    sys.path.insert(0, str(VENDOR))
    from utils.sh_utils import eval_sh

    def sh_colors(inputs, settings):
        direction = F.normalize(inputs["means3D"] - settings["campos"], dim=1)
        return eval_sh(settings["sh_degree"], inputs["shs"].transpose(1, 2), direction) + 0.5

    def rasterize(settings, inputs):
        return rasterizer.GaussianRasterizer(rasterizer.GaussianRasterizationSettings(**settings))(**inputs)

    provenance = dict(revision=git(REPO, "rev-parse", "HEAD").decode().strip(), package=str(package),
                      extension=str(extension), extension_sha256=digest(extension), pytorch=str(torch.__version__),
                      cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
    if provenance["extension_sha256"] != expected_extension_sha256.lower():
        raise RuntimeError(f"Expected corrected extension SHA-256 {expected_extension_sha256}. "
                           f"Loaded {extension} with SHA-256 {provenance['extension_sha256']}")
    return rasterize, sh_colors, provenance


def loss_backends():
    from utils.loss_utils import l1_loss, ssim
    try:
        from fused_ssim import fused_ssim
    except ImportError:
        fused_ssim = None

    def objective(image, target, reference=False):
        similarity = ssim(image, target) if reference or fused_ssim is None else fused_ssim(image[None], target[None])
        return 0.8 * l1_loss(image, target) + 0.2 * (1 - similarity)

    return objective, "fused_ssim" if fused_ssim else "torch_ssim"


def gradients(outputs, leaves, target, weights, loss, reference=False):
    rgb, depth = outputs
    objectives = dict(rgb=(rgb * weights[0]).sum(), depth=(depth * weights[1]).sum(),
                      training=loss(rgb.clamp(0, 1), target, reference))
    out = {}
    for key, value in objectives.items():
        derivatives = torch.autograd.grad(value, tuple(leaves.values()), retain_graph=key != "training",
                                          allow_unused=reference)
        out[key] = {k: g if g is not None else torch.zeros_like(leaves[k])
                    for k, g in zip(leaves, derivatives)}
    return out, objectives["training"].item()


def check_case(rasterize, sh_colors, loss, beta, camera):
    settings, initial, target, weights = training_fixture(camera)
    settings = {k: v.cuda() if torch.is_tensor(v) else v for k, v in settings.items()}
    settings["kernel_beta"] = beta
    cfg64 = {k: v.double() if torch.is_tensor(v) else v for k, v in settings.items()}
    raw = inputs_for_case(initial, torch.float32, "cuda")
    raw64 = inputs_for_case(initial, torch.float64, "cuda")
    inputs = activate(raw)
    args64 = activate(raw64)
    result = rgb, _, depth = rasterize(settings, inputs)
    state = boundary_state(rasterize, settings, inputs, result, sh_colors)
    with torch.no_grad():
        q, opacity, z, cov = projected_terms(cfg64, args64)
        alpha = radial_alpha(q, opacity, beta)
        # The observed tile rectangles gate support. Within them independently
        # predict the per-splat cutoff mask from conics and opacity.
        mask = (alpha >= 1/255).cpu() & state["tiles"]
        # Also check the radius used to construct those rectangles.
        mid = cov.diagonal(dim1=-2, dim2=-1).mean(-1)
        sigma = (mid + (mid.square() - torch.linalg.det(cov)).clamp_min(.1).sqrt()).sqrt()
        radius_factor = 3. if beta == 2 else (2 * (opacity * 255).log()).pow(1/beta)
        radius = (radius_factor * sigma).ceil().long()
        cutoff_margin = (alpha.cpu() - 1/255).abs()[state["tiles"]].min().item()
        order = tuple(z.argsort().tolist())
        bounds = {"alpha_upper": float(opacity.max()), "transmittance_lower": float((1-opacity).prod())}
        active = state["active"]
        overlap = any(bool((active[i] & active[j]).any()) for i in range(len(active)) for j in range(i))
        partial_occlusion = any(bool((active[i] & active[j]).any() and (active[j] & ~active[i]).any())
                                for n, j in enumerate(order) for i in order[:n])
        neighborhood = []
        rng = torch.Generator().manual_seed(SEED + camera)
        directions = {k: torch.randn(raw[k].shape, generator=rng).cuda().sign() for k in raw if k != "means2D"}
        for sign in (-1, 1):
            shifted = dict(raw, **{k: raw[k] + sign * 5e-5 * v for k, v in directions.items()})
            a = activate(shifted)
            neighborhood.append(boundary_delta(state, boundary_state(rasterize, settings, a,
                                                                       rasterize(settings, a), sh_colors)))
    ref_rgb, ref_depth = fixed_support_render(cfg64, args64, active.cuda(), order, sh_colors)
    target = target.cuda()
    weights = [w.cuda().contiguous() for w in weights]
    actual, gpu_loss = gradients((rgb, depth), raw, target, weights, loss)
    reference, ref_loss = gradients((ref_rgb, ref_depth), raw64, target.double(), weights, loss, True)

    def compare(a, b, stage):
        atol, rtol = TOLERANCES[stage]
        return tensor_metrics(b.detach().double(), a.detach().double(), atol=atol, rtol=rtol)

    invariants = dict(all_contribute=bool(active.flatten(1).any(dim=1).all()), overlap=overlap,
                      partial_occlusion=partial_occlusion, depth_order=state["order"] == order,
                      depth_separation=bool(z.sort().values.diff().min() > .01),
                      cutoff_mask=torch.equal(mask, active), radii=torch.equal(radius, result[1].long()),
                      stable_neighborhood=not any(any(x.values()) for x in neighborhood),
                      away_from_beta1_floor=beta != 1 or bool((q[active.cuda()] > 1e-8).all()),
                      no_alpha_cap_or_termination=bounds["alpha_upper"] < .99 and bounds["transmittance_lower"] > 1e-4,
                      smooth_loss_sign=torch.equal((rgb.clamp(0, 1)-target).sign(),
                                                   (ref_rgb.clamp(0, 1)-target).sign()),
                      no_rgb_clipping=bool(((rgb > 0) & (rgb < 1)).all()),
                      no_sh_clamp=not bool(state["sh_clamp"].any()))
    comparisons = {
        "forward": {key: compare(a, b, "forward") for key, a, b in
                    (("rgb", rgb, ref_rgb), ("depth", depth, ref_depth),
                     ("loss", torch.tensor(gpu_loss), torch.tensor(ref_loss)))},
        **{objective: {k: compare(actual[objective][k], value, "training" if objective == "training" else "probe")
                       for k, value in gradients64.items()} for objective, gradients64 in reference.items()},
    }
    # Retain each individual placeholder comparison, including the required z zeros.
    screen = {key: dict(cuda=value["means2D"].detach().tolist(),
                        reference=reference[key]["means2D"].detach().tolist())
              for key, value in actual.items()}
    issues = []
    if not all(invariants[k] for k in ("stable_neighborhood", "cutoff_mask", "radii", "depth_order")):
        issues.append("rasterization_support_or_order_discrepancy")
    if not invariants["away_from_beta1_floor"]:
        issues.append("beta1_center_or_derivative_floor")
    if not all(invariants[k] for k in ("smooth_loss_sign", "no_rgb_clipping", "no_sh_clamp")):
        issues.append("loss_or_appearance_branch_discrepancy")
    if any(not result["passed"] for group in comparisons.values() for result in group.values()):
        issues.append("numerical_discrepancy_requires_investigation")
    return dict(beta=beta, camera=camera, invariants=invariants, order=order, mask_counts=active.sum((1, 2)).tolist(),
                neighborhood=neighborhood, cutoff_margin=cutoff_margin, bounds=bounds, comparisons=comparisons,
                screen=screen, issues=issues, passed=all(invariants.values()) and
                all(x["passed"] for group in comparisons.values() for x in group.values()))


def run_report(output, provenance, cases):
    output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(provenance=provenance, cases=[], status="error")
    with output.open("x", encoding="utf-8") as stream:
        try:
            for case in cases:
                report["cases"].append(case)
                print(f"beta={case['beta']} camera={case.get('camera', 'train')}: "
                      f"{'PASS' if case['passed'] else 'FAIL'}", flush=True)
                if not case["passed"]:
                    print("  ", case.get("error") or {
                        "invariants": [k for k, passed in case.get("invariants", {}).items() if not passed],
                        "comparisons": [f"{objective}/{name}" for objective, group in case.get("comparisons", {}).items()
                                        for name, entry in group.items() if not entry["passed"]],
                    }, flush=True)
            report["status"] = "passed" if all(c["passed"] for c in report["cases"]) else "failed"
        except Exception as error:
            report["error"] = str(error)
            raise
        finally:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    return int(report["status"] != "passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rasterizer-dir", type=Path)
    parser.add_argument("--expected-extension-sha256", required=True, help="Hash from the corrected Stage 3B report")
    args = parser.parse_args()
    rasterize, sh_colors, provenance = runtime(args.rasterizer_dir, args.expected_extension_sha256)
    loss, provenance["ssim"] = loss_backends()
    provenance["tolerances_atol_rtol"] = TOLERANCES
    return run_report(args.output, provenance, (check_case(rasterize, sh_colors, loss, beta, camera)
                                                for beta in BETAS for camera in (0, 1)))


if __name__ == "__main__":
    raise SystemExit(main())
