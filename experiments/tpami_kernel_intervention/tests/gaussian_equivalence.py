#!/usr/bin/env python3
"""Build isolated 3DGS renderers and compare fixed beta=2 on shared inputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch

EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
RASTERIZER = Path("submodules/diff-gaussian-rasterization")
GLM = Path("third_party/glm")
PINNED_3DGS = "54c035f7834b564019656c3e3fcc3646292f727d"
PINNED_RASTERIZER = "9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0"
PINNED_GLM = "5c46b9c07008ae65cb81ab79cd677ecc1934b903"
PRE_INTERVENTION = "4e7b75372850ead5d5a59557dc7db3d4a5e75ea8"
SEED = 502
TOLERANCES = {"forward": (2e-7, 2e-6), "backward": (2e-5, 2e-5)}


def make_fixtures():
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    fixtures = {}
    for count, camera, covariance, appearance in (
        (1, 0, "precomputed", "rgb"), (1, 1, "scale_rotation", "sh"),
        (5, 1, "precomputed", "sh"), (5, 0, "scale_rotation", "rgb"),
    ):
        width, height, tanx, tany = (47, 35, 0.9, 0.7) if camera else (41, 33, 0.8, 0.65)
        view = torch.eye(4, dtype=torch.float32)
        if camera:
            view[0, 0], view[0, 2] = 0.96, 0.28
            view[2, 0], view[2, 2] = -0.28, 0.96
            view[3, :3] = torch.tensor([0.16, -0.08, 0.15])
        proj = torch.tensor([[1 / tanx, 0, 0, 0], [0, 1 / tany, 0, 0],
                             [0, 0, 1.001, 1], [0, 0, -0.01, 0]], dtype=torch.float32)
        positions = torch.tensor([[-0.08, 0.06, 1.65], [0.06, -0.01, 1.88],
                                  [0.11, 0.07, 2.35], [-0.13, -0.12, 2.8],
                                  [0.0, 0.0, -1.0]], dtype=torch.float32)[:count]
        inputs = {
            "means3D": (positions + 0.012 * torch.rand((count, 3), generator=rng, dtype=torch.float32)).contiguous(),
            "means2D": torch.zeros_like(positions),
            "opacities": torch.tensor([[0.62], [0.13], [0.47], [0.28], [0.34]],
                                     dtype=torch.float32)[:count].contiguous(),
        }
        if covariance == "precomputed":
            cov = torch.tensor([[0.025, 0.007, -0.003, 0.061, 0.002, 0.034]], dtype=torch.float32)
            inputs["cov3D_precomp"] = cov * torch.linspace(1, 1.5, count, dtype=torch.float32)[:, None]
        else:
            inputs["scales"] = torch.tensor([[0.09, 0.21, 0.15]], dtype=torch.float32) * (
                1 + torch.rand((count, 3), generator=rng, dtype=torch.float32)
            )
            rotations = torch.rand((count, 4), generator=rng, dtype=torch.float32) - 0.5
            rotations[:, 0] += 1
            inputs["rotations"] = torch.nn.functional.normalize(rotations, dim=1)
        if appearance == "rgb":
            inputs["colors_precomp"] = torch.rand((count, 3), generator=rng, dtype=torch.float32)
        else:
            inputs["shs"] = 0.35 * (torch.rand((count, 9, 3), generator=rng, dtype=torch.float32) - 0.5)
        settings = {
            "image_height": height, "image_width": width, "tanfovx": tanx, "tanfovy": tany,
            "bg": torch.tensor([0.13, 0.22, 0.04], dtype=torch.float32), "scale_modifier": 1.12,
            "viewmatrix": view, "projmatrix": view @ proj, "sh_degree": 2,
            "campos": torch.linalg.inv(view)[3, :3].contiguous(), "prefiltered": False, "debug": False,
        }
        rgb = torch.rand((3, height, width), generator=rng, dtype=torch.float32) - 0.5
        depth = torch.rand((1, height, width), generator=rng, dtype=torch.float32) - 0.5
        for antialiasing in (False, True):
            name = f"n{count}_cam{camera}_{covariance}_{appearance}_aa{int(antialiasing)}"
            fixtures[name] = {"settings": dict(settings, antialiasing=antialiasing),
                              "inputs": inputs, "rgb_upstream": rgb, "depth_upstream": depth}
    return fixtures


def tensor_metrics(reference, candidate, *, exact=False, atol=0.0, rtol=0.0):
    info = {"reference_shape": list(reference.shape), "candidate_shape": list(candidate.shape),
            "reference_dtype": str(reference.dtype), "candidate_dtype": str(candidate.dtype),
            "finite": bool(torch.isfinite(reference).all() and torch.isfinite(candidate).all())}
    if reference.shape != candidate.shape or reference.dtype != candidate.dtype or not info["finite"]:
        return dict(info, passed=False)
    first, second = reference.double(), candidate.double()
    delta = (second - first).abs()
    rmse = delta.square().mean().sqrt().item()
    reference_rms = first.square().mean().sqrt().item()
    return dict(info, passed=bool((delta <= atol + rtol * first.abs()).all()) if not exact
                else torch.equal(reference, candidate),
                max_abs=delta.max().item(), mean_abs=delta.mean().item(), rmse=rmse,
                relative_l2=rmse / reference_rms if reference_rms else None)


def flatten(record):
    tensors = {f"forward/{name}": value for name, value in record["forward"].items()}
    for objective, gradients in record["backward"].items():
        tensors.update({f"backward/{objective}/{name}": value for name, value in gradients.items()})
    return tensors


def compare_runs(original, controlled):
    if not original or len(original) != len(controlled):
        raise ValueError("Expected equal, nonempty repeat counts")
    groups = {"cross": list(zip(original, controlled)),
              "original_repeat": [(original[0], run) for run in original[1:]],
              "controlled_repeat": [(controlled[0], run) for run in controlled[1:]]}
    summary = {}
    for group, pairs in groups.items():
        for ref, run in pairs:
            first, second = flatten(ref), flatten(run)
            if first.keys() != second.keys():
                raise ValueError(f"Mismatched result tensors for {group}")
            for name in first:
                atol, rtol = TOLERANCES[name.split("/", 1)[0]]
                exact = name in {"forward/radii", "forward/visibility"}
                metrics = tensor_metrics(first[name], second[name], exact=exact, atol=atol, rtol=rtol)
                summary.setdefault(name, {}).setdefault(group, []).append(metrics)
    return summary


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *map(str, args)])


def clean_revision(root, expected, paths=()):
    git_root = Path(os.fsdecode(git(root, "rev-parse", "--show-toplevel").strip())).resolve()
    if not paths and git_root != root.resolve():
        raise RuntimeError(f"{root} must be its own Git checkout, found {git_root}")
    revision = git(root, "rev-parse", "HEAD").decode().strip()
    if expected and revision != expected:
        raise RuntimeError(f"{root}: expected pinned revision {expected}, found {revision}")
    if git(root, "status", "--porcelain", "--untracked-files=no", "--ignore-submodules=none", "--", *paths).strip():
        raise RuntimeError(f"Tracked changes in renderer source {root}. Use a pristine matching checkout.")
    return revision


def tracked_files(root, scope):
    for path in git(root, "ls-files", "-z", "--", scope).split(b"\0"):
        if path:
            relative = Path(os.fsdecode(path))
            if (root / relative).is_file():
                yield relative


def copy_sources(root, scope, destination):
    for path in tracked_files(root, scope):
        target = destination / path.relative_to(scope)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / path, target)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes(root):
    extensions = {".h", ".hpp", ".inl", ".cuh", ".cu", ".cpp", ".py"}
    return {p.relative_to(root).as_posix(): digest(p)
            for p in sorted(root.rglob("*")) if p.is_file() and p.suffix in extensions}


def prepare_sources(original_root, output):
    original_src = original_root / RASTERIZER
    glm_src = original_src / GLM
    vendor_scope = (EXPERIMENT / "vendor/gaussian-splatting" / RASTERIZER).relative_to(REPO)
    revisions = {
        "original": {"3dgs": clean_revision(original_root, PINNED_3DGS),
                     "rasterizer": clean_revision(original_src, PINNED_RASTERIZER),
                     "glm": clean_revision(glm_src, PINNED_GLM)},
        "controlled": {"project": clean_revision(REPO, None, (vendor_scope,)),
                       "pre_intervention_snapshot": PRE_INTERVENTION},
    }
    builds = {role: output / f"build_{role}" for role in revisions}
    copy_sources(original_src, Path("."), builds["original"])
    copy_sources(glm_src, Path("."), builds["original"] / GLM)
    copy_sources(REPO, vendor_scope, builds["controlled"])
    hashes = {role: source_hashes(build) for role, build in builds.items()}
    names = sorted(hashes["original"].keys() | hashes["controlled"].keys())
    differences = [name for name in names if hashes["original"].get(name) != hashes["controlled"].get(name)]
    return revisions, builds, hashes, differences


def run_logged(command, cwd, env, log):
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command exited with status {result.returncode}. See {log}")


def run_suite(original, output, repeats, report):
    fixtures = make_fixtures()
    inputs = output / "inputs.pt"
    torch.save(fixtures, inputs)
    report.update(seed=SEED, serialized_inputs_sha256=digest(inputs), repeats=repeats,
                  fixtures=list(fixtures), tolerances_atol_rtol=TOLERANCES)
    revisions, builds, hashes, differences = prepare_sources(original, output)
    report.update(revisions=revisions, source_sha256=hashes, differing_source_files=differences)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch and a visible V100 are required")
    arch = torch.cuda.get_device_capability(0)
    if arch != (7, 0):
        raise RuntimeError(f"Expected SM 7.0 for the V100 comparison, got {arch}")
    env = dict(os.environ, TORCH_CUDA_ARCH_LIST="7.0")
    env.pop("PYTHONPATH", None)
    env.pop("TORCH_NVCC_FLAGS", None)
    report["build_environment"] = {key: env.get(key) for key in
                                   ("TORCH_CUDA_ARCH_LIST", "CC", "CXX", "CUDAHOSTCXX", "CUDA_HOME")}
    report["nvcc"] = subprocess.check_output(["nvcc", "--version"], text=True).strip()
    worker = Path(__file__).with_name("gaussian_equivalence_worker.py")
    report["runtime"] = {}
    results = {}
    for role, build in builds.items():
        print(f"Building and testing {role}: {build}", flush=True)
        run_logged([sys.executable, "-I", "setup.py", "build_ext", "--inplace"], build, env,
                   output / f"{role}_build.log")
        result_file = output / f"{role}.pt"
        run_logged([sys.executable, "-I", str(worker), role, str(build), str(inputs),
                    str(result_file), str(repeats)], build, env, output / f"{role}_worker.log")
        payload = torch.load(result_file, map_location="cpu", weights_only=True)
        runtime = payload["runtime"]
        runtime["extension_sha256"] = digest(Path(runtime["extension"]))
        report["runtime"][role] = runtime
        results[role] = payload["results"]
    if results["original"].keys() != fixtures.keys() or results["controlled"].keys() != fixtures.keys():
        raise RuntimeError("Renderer outputs do not cover the same fixtures")
    report["comparisons"] = {}
    failures = []
    for fixture in fixtures:
        comparisons = compare_runs(results["original"][fixture], results["controlled"][fixture])
        report["comparisons"][fixture] = comparisons
        for tensor, groups in comparisons.items():
            for group, checks in groups.items():
                failures.extend(f"{fixture} {tensor} {group}[{i}]"
                                for i, check in enumerate(checks) if not check["passed"])
        for stage in TOLERANCES:
            maxima = {}
            for group in ("cross", "original_repeat", "controlled_repeat"):
                values = (check["max_abs"] for tensor, groups in comparisons.items()
                          if tensor.startswith(stage + "/") for check in groups[group]
                          if "max_abs" in check)
                maxima[group] = max(values, default=float("nan"))
            print(f"{fixture} {stage}: max abs cross={maxima['cross']:.6g} "
                  f"original repeat={maxima['original_repeat']:.6g} "
                  f"controlled repeat={maxima['controlled_repeat']:.6g}")
    report["failures"] = failures
    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    return not failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=REPO / "external/gaussian-splatting")
    parser.add_argument("--output", required=True, type=Path, help="New directory for builds, logs and report")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least 2")
    original, output = args.original.resolve(), args.output.resolve()
    if output.is_relative_to(original) or output.is_relative_to(EXPERIMENT / "vendor"):
        parser.error("--output must be outside both renderer source trees")
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "error"}
    try:
        passed = run_suite(original, output, args.repeats, report)
        report["status"] = "passed" if passed else "failed"
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as error:
        report["error"] = str(error)
        print(f"ERROR {error}", file=sys.stderr)
    path = output / "equivalence_report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{report['status'].upper()} | {path}")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
