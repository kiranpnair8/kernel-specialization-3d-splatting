#!/usr/bin/env python3
"""Targeted Stage 3B GPU step sweeps and fixed-support float64 comparisons."""

import argparse
import json
from pathlib import Path
import sys

import torch

from gaussian_equivalence import REPO, digest, git
from gaussian_equivalence_worker import load_renderer
from gpu_extended_gradient_validation import (
    CENTER_SCREEN_STEP, DEFAULT_STEP, SCREEN_STEP, fixtures, measure_case, summarize,
)
from stage3b_reference import fixed_support_render

DIAGNOSTIC_STEPS = (5e-4, 1e-4, 5e-5, 1e-5, 2e-6)
MODIFIERS = (0.8, 1.0, 1.12, 1.5)


def historical_center(report):
    """Keep cusp_fail as well as boundary, nonfinite, and generic failures."""
    return [{**row, "beta": case["beta"]} for case in report["cases"] if case["case"] == "center"
            for row in case["comparisons"] if row["parameter"] == "screen_ndc"]


def reference_gradients(settings, values, state, weights, sh_colors):
    inputs = {name: value.double().requires_grad_() for name, value in values.items()}
    config = {name: value.double() if torch.is_tensor(value) else value for name, value in settings.items()}
    active = state["active"].to(inputs["means3D"].device)
    rgb, depth = fixed_support_render(config, inputs, active, state["order"], sh_colors)
    result = {}
    for name, image in (("rgb", rgb), ("depth", depth)):
        grad = torch.autograd.grad((image * weights[name]).sum(), tuple(inputs.values()),
                                   allow_unused=True, retain_graph=name == "rgb")
        result[name] = {key: torch.zeros_like(inputs[key]) if value is None else value
                        for key, value in zip(inputs, grad)}
    return result


def diagnostic_cases():
    cases = fixtures()
    base = cases["n1_cam1_scale_rotation_sh_aa0"]
    for modifier in MODIFIERS:
        yield (f"scale_modifier_{modifier:g}", dict(base, settings=dict(base["settings"], scale_modifier=modifier)),
               [("scales", (0, i), DEFAULT_STEP) for i in range(3)])
    case = cases["center"]
    yield "center", case, [("screen_ndc", (i,), CENTER_SCREEN_STEP) for i in range(2)]
    case = cases["near_center"]
    yield "near_center", case, [("screen_ndc", (i,), SCREEN_STEP) for i in range(2)]
    for label, parameter, components in (("n1_cam0_precomputed_rgb_aa1", "cov3D_precomp", 6),
                                         ("n1_cam1_scale_rotation_sh_aa1", "scales", 3)):
        yield f"aa_compensation_{parameter}", cases[label], [
            (parameter, (0, i), DEFAULT_STEP) for i in range(components)
        ]
    for aa in (0, 1):
        for label in ("n5_cam0_scale_rotation_rgb", "n5_cam1_precomputed_sh"):
            name = f"{label}_aa{aa}"
            case = cases[name]
            probes = [("means3D", (0, i), DEFAULT_STEP) for i in range(3)]
            probes += [("screen_ndc", (i,), SCREEN_STEP) for i in range(2)]
            probes += [("opacities", (0, 0), DEFAULT_STEP)]
            for param, count in (("cov3D_precomp", 6), ("scales", 3), ("rotations", 4)):
                if param in case["inputs"]:
                    probes.extend((param, (0, i), DEFAULT_STEP) for i in range(count))
            yield name, case, probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rasterizer-dir", type=Path, help="Use a verified in-place build in this source directory")
    parser.add_argument("--historical-report", type=Path, help="Include exact-center rows from the Stage 3 HPC JSON")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        parser.error("A visible SM 7.0 GPU with CUDA-enabled PyTorch is required")
    if args.rasterizer_dir:
        rasterizer, package, extension = load_renderer(args.rasterizer_dir.resolve(), controlled=True)
    else:
        import diff_gaussian_rasterization as rasterizer
        package, extension = Path(rasterizer.__file__), Path(rasterizer._C.__file__)
    from gpu_smoke_test import weighted_difference
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor/gaussian-splatting"))
    from utils.sh_utils import eval_sh

    def rasterize(settings, inputs):
        return rasterizer.GaussianRasterizer(rasterizer.GaussianRasterizationSettings(**settings))(**inputs)

    def sh_colors(inputs, settings):
        direction = torch.nn.functional.normalize(inputs["means3D"] - settings["campos"], dim=1)
        return eval_sh(settings["sh_degree"], inputs["shs"].transpose(1, 2), direction) + 0.5

    report = {
        "revision": git(REPO, "rev-parse", "HEAD").decode().strip(), "package": str(package),
        "extension": str(extension), "extension_sha256": digest(extension), "pytorch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda, "cases": [],
    }
    if args.historical_report:
        report["historical_center"] = historical_center(json.loads(args.historical_report.read_text(encoding="utf-8")))
        for row in report["historical_center"]:
            if row["primary"]:
                print(f"Historical beta={row['beta']} center {row['index']} {row['objective']}: "
                      f"{row['status']} analytical={row['analytical']} numerical={row['numerical']} "
                      f"left={row['left_slope']} right={row['right_slope']}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failed = False
    with args.output.open("x", encoding="utf-8") as output:
        try:
            for beta in (1, 2, 4):
                for name, case, probes in diagnostic_cases():
                    invariants, rows, order = measure_case(
                        rasterize, sh_colors, name, case, beta, weighted_difference, selected_probes=probes,
                        diagnostic_steps=DIAGNOSTIC_STEPS, reference=reference_gradients,
                    )
                    opacity = case["inputs"]["opacities"].flatten()
                    alpha_upper = (opacity + max(DIAGNOSTIC_STEPS)).clamp_max(1)
                    summary = summarize(rows)
                    controlled_case = name.startswith(("scale_modifier_", "aa_compensation_")) or name == "center"
                    reference_failures = sum(not row["reference_comparison"]["close"] for row in rows if row["primary"])
                    failed |= (not all(invariants.values()) or bool(summary["failed"]) or
                               (controlled_case and bool(summary["boundary"] or reference_failures)))
                    report["cases"].append(dict(
                        beta=beta, case=name, scale_modifier=case["settings"]["scale_modifier"], order=order,
                        raw_alpha_upper_bound=float(alpha_upper.max()), transmittance_lower_bound=float((1-alpha_upper).prod()),
                        invariants=invariants, summary=summary, primary_reference_failures=reference_failures,
                        comparisons=rows,
                    ))
                    print(f"beta={beta} {name}: {summary}, reference disagreements={reference_failures}", flush=True)
            report["status"] = "failed" if failed else "passed"
        except Exception as error:
            report["status"] = "error"
            report["error"] = str(error)
            raise
        finally:
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")
    print(f"{report['status'].upper()} | {args.output}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
