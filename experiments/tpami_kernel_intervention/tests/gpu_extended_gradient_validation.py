#!/usr/bin/env python3
"""Check Experiment 5 training gradients with fixed-step GPU finite differences."""

import argparse
import itertools
import json
import math
from pathlib import Path
import sys

import torch

from gaussian_equivalence import digest, git, make_fixtures, REPO

ATOL, RTOL = 3e-4, 1e-2
SCREEN_STEP = 1e-5
CENTER_SCREEN_STEP = 1e-4
STEPS = {"colors_precomp": 5e-4, "shs": 5e-4}
DEFAULT_STEP = 5e-5
TILE_SIZE = 16
OBJECTIVES = ("rgb", "depth")


def fixtures():
    cases = make_fixtures()
    rng = torch.Generator().manual_seed(503)
    for case in cases.values():
        case["settings"]["scale_modifier"] = 1.0
        if "shs" in case["inputs"]:
            sh = case["inputs"]["shs"]
            extra = 0.08 * (torch.rand((len(sh), 7, 3), generator=rng) - 0.5)
            case["inputs"] = dict(case["inputs"], shs=torch.cat((sh, extra), dim=1))
            case["settings"]["sh_degree"] = 3
        if len(case["inputs"]["means3D"]) > 1:
            case["inputs"] = dict(case["inputs"], opacities=torch.tensor([[0.85], [0.13], [0.47], [0.28], [0.34]]))
            # Reverse the visible depth order in the antialiased cases.
            if case["settings"]["antialiasing"]:
                case["inputs"]["means3D"] = case["inputs"]["means3D"].clone()
                case["inputs"]["means3D"][:4, 2] = case["inputs"]["means3D"][:4, 2].flip(0)
    scale = cases["n1_cam1_scale_rotation_sh_aa0"]
    cases["nonunit_scale_modifier"] = dict(scale, settings=dict(scale["settings"], scale_modifier=1.12))
    base = cases["n1_cam0_precomputed_rgb_aa0"]
    for name, ndc, opacity in (("center", 0., 0.53), ("near_center", 2e-4, 0.53),
                               ("near_cutoff", 0., 1 / 255 + 2e-5)):
        proj = torch.eye(4)
        proj[3, 0] = ndc
        settings = dict(base["settings"], image_height=33, image_width=33,
                        projmatrix=proj, bg=torch.zeros(3))
        inputs = dict(base["inputs"], means3D=torch.tensor([[0., 0., 1.65]]),
                      opacities=torch.tensor([[opacity]]))
        rgb = torch.zeros((3, 33, 33))
        depth = torch.zeros((1, 33, 33))
        rgb[:, 16, 16] = torch.tensor([0.25, -0.1, 0.4])
        depth[:, 16, 16] = 0.4
        cases[name] = {"settings": settings, "inputs": inputs, "rgb_upstream": rgb, "depth_upstream": depth}
    return cases


def shifted_projection(matrix, axis, step):
    """Shift projected positions by step in NDC while holding view geometry fixed."""
    shifted = matrix.clone()
    shifted[:, axis] += step * matrix[:, 3]
    return shifted


def project(means, projection):
    homogeneous = torch.cat((means, torch.ones_like(means[:, :1])), dim=1) @ projection
    return homogeneous[:, :2] / (homogeneous[:, 3:] + 1e-7)


def tile_masks(inputs, settings, radii):
    width, height = settings["image_width"], settings["image_height"]
    centers = pixel_centers(inputs, settings)
    mask = torch.zeros((len(radii), height, width), dtype=torch.bool)
    for index, ((x, y), radius) in enumerate(zip(centers.tolist(), radii.tolist())):
        if radius <= 0:
            continue
        x0 = max(0, int((x - radius) / TILE_SIZE)) * TILE_SIZE
        y0 = max(0, int((y - radius) / TILE_SIZE)) * TILE_SIZE
        x1 = min(width, int((x + radius + TILE_SIZE - 1) / TILE_SIZE) * TILE_SIZE)
        y1 = min(height, int((y + radius + TILE_SIZE - 1) / TILE_SIZE) * TILE_SIZE)
        mask[index, y0:y1, x0:x1] = True
    return mask


def pixel_centers(inputs, settings):
    means = inputs["means3D"]
    homogeneous = torch.cat((means, torch.ones_like(means[:, :1])), dim=1) @ settings["projmatrix"]
    ndc = homogeneous[:, :2] * (1.0 / (homogeneous[:, 3:] + 1e-7))
    size = ndc.new_tensor([settings["image_width"], settings["image_height"]])
    # ndc2Pix uses double constants and rounds the final pixel coordinate to float32.
    return (((ndc.double() + 1) * size - 1) * 0.5).to(ndc.dtype)


def boundary_delta(center, endpoint):
    active = center["active"] ^ endpoint["active"]
    shared = center["tiles"] & endpoint["tiles"]
    return {
        "alpha_cutoff_flips": int((active & shared).sum()),
        "active_tile_flips": int((active & ~shared).sum()),
        "tile_coverage_pixel_changes": int((center["tiles"] ^ endpoint["tiles"]).sum()),
        "visibility_changes": int((center["visibility"] ^ endpoint["visibility"]).sum()),
        "depth_order_changes": int(center["order"] != endpoint["order"]),
        "sh_clamp_changes": int((center["sh_clamp"] ^ endpoint["sh_clamp"]).sum()),
    }


@torch.no_grad()
def boundary_state(rasterize, settings, inputs, result, sh_colors):
    _, radii, _ = result
    # Channel-tagged probes run the actual compositor. Color has no effect
    # on support, sorting, or transmittance. Use three tags per probe.
    probe_inputs = {name: value for name, value in inputs.items() if name not in ("shs", "colors_precomp")}
    active = []
    count = len(radii)
    for start in range(0, count, 3):
        stop = min(start + 3, count)
        tags = torch.zeros((count, 3), device=radii.device)
        tags[start:stop] = torch.eye(3, device=radii.device)[:stop - start]
        image, probe_radii, _ = rasterize(dict(settings, bg=torch.zeros_like(settings["bg"])),
                                         dict(probe_inputs, colors_precomp=tags))
        if not torch.equal(radii, probe_radii):
            raise RuntimeError("Color tagging changed primitive radii")
        active.append((image[:stop - start] > 0).cpu())
    active = torch.cat(active)
    tiles = tile_masks(inputs, settings, radii)
    if (active & ~tiles).any():
        raise RuntimeError("Observed a tagged contribution outside the reconstructed tile bounds")
    visibility = (radii > 0).cpu()
    means = inputs["means3D"]
    view = settings["viewmatrix"]
    depths = means @ view[:3, 2] + view[3, 2]
    order = tuple(i for i in depths.argsort(stable=True).tolist() if visibility[i])
    clamp = torch.empty(0, dtype=torch.bool)
    if "shs" in inputs:
        clamp = (sh_colors(inputs, settings) <= 0).cpu()
    return dict(active=active, tiles=tiles, visibility=visibility, order=order, sh_clamp=clamp)


def comparison(analytical, numerical):
    if not (math.isfinite(analytical) and math.isfinite(numerical)):
        return dict(absolute_error=None, relative_error=None, close=False)
    error = abs(analytical - numerical)
    return dict(absolute_error=error, relative_error=error / abs(analytical) if analytical else None,
                close=error <= ATOL + RTOL * abs(analytical))


def finite_number(value):
    return value if math.isfinite(value) else None


def probes(case_name, inputs):
    # Every component on primitive 0, plus position and opacity on the other
    # primitives. Culled gradients are verified separately for every tensor.
    parameters = ("scales",) if case_name == "nonunit_scale_modifier" else tuple(inputs)
    for name in parameters:
        if name == "means2D":
            continue
        for index in itertools.product(*(range(dim) for dim in inputs[name].shape[1:])):
            for primitive in range(len(inputs[name]) if name in ("means3D", "opacities") else 1):
                yield name, (primitive, *index), STEPS.get(name, DEFAULT_STEP)
    if case_name != "nonunit_scale_modifier":
        for axis in (0, 1):
            yield "screen_ndc", (axis,), CENTER_SCREEN_STEP if case_name == "center" else SCREEN_STEP


def perturb(settings, inputs, name, index, distance):
    if name == "screen_ndc":
        axis, = index
        return dict(settings, projmatrix=shifted_projection(settings["projmatrix"], axis, distance)), inputs, distance
    value = inputs[name].clone()
    value[index] += distance
    return settings, dict(inputs, **{name: value}), (value[index] - inputs[name][index]).item()


def measure_case(rasterize, sh_colors, case_name, fixture, beta, weighted_difference, device="cuda",
                 selected_probes=None, diagnostic_steps=None, reference=None):
    settings = {key: val.to(device) if torch.is_tensor(val) else val for key, val in fixture["settings"].items()}
    settings["kernel_beta"] = beta
    inputs = {name: value.to(device).detach().requires_grad_() for name, value in fixture["inputs"].items()}
    weights = {name: fixture[f"{name}_upstream"].to(device).contiguous() for name in OBJECTIVES}
    rgb, radii, depth = rasterize(settings, inputs)
    gradients = {
        objective: dict(zip(inputs, torch.autograd.grad(
            (rgb, depth), tuple(inputs.values()),
            (weights["rgb"] if objective == "rgb" else torch.zeros_like(rgb),
             weights["depth"] if objective == "depth" else torch.zeros_like(depth)),
            retain_graph=objective == "rgb",
        ))) for objective in OBJECTIVES
    }
    detached = {key: value.detach() for key, value in inputs.items()}
    center = (rgb.detach(), radii, depth.detach())
    state = boundary_state(rasterize, settings, detached, center, sh_colors)
    reference_gradients = reference(settings, detached, state, weights, sh_colors) if reference else None
    behind = (detached["means3D"] @ settings["viewmatrix"][:3, 2] + settings["viewmatrix"][3, 2]) <= 0.2
    invariants = {
        "finite": all(bool(torch.isfinite(x).all()) for x in (
            rgb, depth, *(g for grad in gradients.values() for g in grad.values())
        )),
        "has_contribution": bool(state["active"].any()),
        "overlap_when_expected": len(radii) == 1 or bool((state["active"].sum(dim=0) > 1).any()),
        "behind_camera_zero": bool((radii[behind] == 0).all()) and all(
            bool((g[behind] == 0).all()) for grad in gradients.values() for g in grad.values()
        ),
        "screen_z_zero": all(bool((grad["means2D"][:, 2] == 0).all()) for grad in gradients.values()),
    }
    rows = []
    for name, index, step in (probes(case_name, detached) if selected_probes is None else selected_probes):
        sweep_probe = (case_name in ("near_center", "center") and name == "screen_ndc"
                       or case_name == "near_cutoff" and name == "opacities")
        sweep = ((step, SCREEN_STEP, 5e-5) if case_name == "center" else
                 (step, step / 5, step * 10)) if sweep_probe else (step,)
        if diagnostic_steps is not None:
            sweep = diagnostic_steps
        for test_step in sweep:
            with torch.no_grad():
                settings_plus, inputs_plus, actual_plus = perturb(settings, detached, name, index, test_step)
                settings_minus, inputs_minus, actual_minus = perturb(settings, detached, name, index, -test_step)
                plus = rasterize(settings_plus, inputs_plus)
                minus = rasterize(settings_minus, inputs_minus)
                plus_boundary = boundary_delta(state, boundary_state(rasterize, settings_plus, inputs_plus, plus, sh_colors))
                minus_boundary = boundary_delta(state, boundary_state(rasterize, settings_minus, inputs_minus, minus, sh_colors))
                screen_offsets = None
                if name == "screen_ndc":
                    axis = index[0]
                    width = settings["image_width"] if axis == 0 else settings["image_height"]
                    base_pixels = pixel_centers(detached, settings)[:, axis]
                    screen_offsets = [
                        ((pixel_centers(detached, endpoint)[:, axis].double() - base_pixels) * (2 / width)).tolist()
                        for endpoint in (settings_minus, settings_plus)
                    ]
                    if len(base_pixels) == 1:
                        actual_minus, actual_plus = screen_offsets[0][0], screen_offsets[1][0]
            crossed = any(plus_boundary.values()) or any(minus_boundary.values())
            # The exact beta-1 center is a cusp even if pixel membership stays
            # fixed. The center-only objective isolates the symmetric subgradient.
            cusp = beta == 1 and case_name == "center" and name == "screen_ndc"
            for objective, channel in (("rgb", 0), ("depth", 2)):
                grad = gradients[objective]
                analytical = (grad["means2D"][:, index[0]].sum() if name == "screen_ndc" else grad[name][index]).item()
                plus_delta = weighted_difference(plus[channel], center[channel], weights[objective]).item()
                minus_delta = weighted_difference(minus[channel], center[channel], weights[objective]).item()
                forward_slope = plus_delta / actual_plus if actual_plus else math.nan
                backward_slope = minus_delta / actual_minus if actual_minus else math.nan
                separation = actual_plus - actual_minus
                numerical = (weighted_difference(plus[channel], minus[channel], weights[objective]).item()
                             / separation) if separation else math.nan
                if cusp:
                    # Compare the mean of directional slopes at equal physical
                    # distance in the limit, even if the stored endpoints round asymmetrically.
                    numerical = 0.5 * (forward_slope + backward_slope)
                metrics = comparison(analytical, numerical)
                if not all(math.isfinite(v) for v in (analytical, numerical, forward_slope, backward_slope)):
                    status = "nonfinite"
                elif crossed:
                    status = "boundary"
                elif cusp:
                    status = ("cusp_pass" if abs(analytical) <= ATOL and metrics["close"] and
                              forward_slope * backward_slope < 0 else "cusp_fail")
                else:
                    status = "pass" if metrics["close"] else "fail"
                rows.append(dict(parameter=name, index=index, objective=objective, step=test_step, primary=test_step == step,
                                 active_at_center=bool(state["active"].any() if name == "screen_ndc"
                                                       else state["active"][index[0]].any()),
                                 actual_plus=actual_plus, actual_minus=actual_minus,
                                 screen_ndc_offsets=screen_offsets,
                                 analytical=finite_number(analytical), numerical=finite_number(numerical),
                                 left_slope=finite_number(backward_slope), right_slope=finite_number(forward_slope),
                                 minus_boundary=minus_boundary, plus_boundary=plus_boundary, status=status, **metrics))
                if reference_gradients is not None:
                    ref = reference_gradients[objective]
                    value = (ref["means2D"][:, index[0]].sum() if name == "screen_ndc" else ref[name][index]).item()
                    rows[-1].update(reference=finite_number(value), reference_comparison=comparison(value, analytical))
    if case_name == "near_cutoff":
        invariants["cutoff_crossing_detected"] = any(
            row["parameter"] == "opacities" and row["primary"] and row["status"] == "boundary"
            for row in rows
        )
    return invariants, rows, state["order"]


def summarize(rows):
    primary = [row for row in rows if row["primary"]]
    local = [r for r in primary if r["status"] in ("pass", "fail")]
    relative = sorted(r["relative_error"] for r in local if r["relative_error"] is not None)
    return {
        "primary": len(primary),
        "passed": sum(r["status"] in ("pass", "cusp_pass") for r in primary),
        "boundary": sum(r["status"] == "boundary" for r in primary),
        "failed": sum(r["status"] in ("fail", "cusp_fail", "nonfinite") for r in primary),
        "max_relative_error": max(relative, default=None),
        "p95_relative_error": relative[math.ceil(0.95 * len(relative)) - 1] if relative else None,
        "max_absolute_error": max((r["absolute_error"] for r in local), default=None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New JSON report file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        parser.error("A visible SM 7.0 GPU with CUDA-enabled PyTorch is required")
    import diff_gaussian_rasterization as rasterizer
    from diff_gaussian_rasterization import _C
    from gpu_smoke_test import weighted_difference

    if "kernel_beta" not in rasterizer.GaussianRasterizationSettings._fields:
        parser.error(f"Expected the Experiment 5 CUDA package, loaded {rasterizer.__file__}")
    sys_path = Path(__file__).resolve().parents[1] / "vendor/gaussian-splatting"
    sys.path.insert(0, str(sys_path))
    from utils.sh_utils import eval_sh

    def rasterize(settings, inputs):
        return rasterizer.GaussianRasterizer(rasterizer.GaussianRasterizationSettings(**settings))(**inputs)

    def sh_colors(inputs, settings):
        direction = torch.nn.functional.normalize(inputs["means3D"] - settings["campos"], dim=1)
        return eval_sh(settings["sh_degree"], inputs["shs"].transpose(1, 2), direction) + 0.5

    report = {
        "revision": git(REPO, "rev-parse", "HEAD").decode().strip(),
        "pytorch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "package": rasterizer.__file__, "extension": _C.__file__, "extension_sha256": digest(Path(_C.__file__)),
        "atol": ATOL, "rtol": RTOL, "cases": [], "status": "running",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cases = fixtures()
    failures = False
    coverage = {beta: set() for beta in (1, 2, 4)}
    with args.output.open("x", encoding="utf-8") as output:
        try:
            for beta in coverage:
                for case, fixture in cases.items():
                    invariants, rows, order = measure_case(rasterize, sh_colors, case, fixture, beta, weighted_difference)
                    summary = summarize(rows)
                    groups = {p: summarize([r for r in rows if r["parameter"] == p])
                              for p in dict.fromkeys(r["parameter"] for r in rows)}
                    report["cases"].append(dict(case=case, beta=beta, invariants=invariants, depth_order=order,
                                                summary=summary, by_parameter=groups, comparisons=rows))
                    coverage[beta].update((r["parameter"], r["objective"]) for r in rows
                                          if r["primary"] and r["active_at_center"] and r["status"] in ("pass", "fail"))
                    failures |= bool(summary["failed"]) or not all(invariants.values())
                    print(f"beta={beta} {case}: pass={summary['passed']} boundary={summary['boundary']} "
                          f"fail={summary['failed']} invariants={all(invariants.values())}", flush=True)
                    for parameter, result in groups.items():
                        if result["failed"]:
                            print(f"  {parameter}: {result['failed']} failed, max abs {result['max_absolute_error']}")
            expected = set(itertools.product(
                ("means3D", "screen_ndc", "cov3D_precomp", "scales", "rotations", "colors_precomp", "shs", "opacities"),
                OBJECTIVES,
            ))
            report["missing_local_coverage"] = {str(b): sorted(expected - covered) for b, covered in coverage.items()}
            for beta, missing in report["missing_local_coverage"].items():
                if missing:
                    print(f"beta={beta} missing active, locally differentiable checks: {missing}", flush=True)
            failures |= any(report["missing_local_coverage"].values())
            report["status"] = "failed" if failures else "passed"
        except Exception as error:
            report["status"] = "error"
            report["error"] = str(error)
            raise
        finally:
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")
    print(f"{report['status'].upper()} | {args.output}")
    return int(failures)


if __name__ == "__main__":
    raise SystemExit(main())
