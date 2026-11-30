"""Run a single renderer in a fresh interpreter. Invoked by gaussian_equivalence.py."""

import argparse
import importlib.util
import os
from pathlib import Path
import sys

import torch


def load_renderer(build, controlled):
    sys.path.insert(0, str(build))
    expected = build / "diff_gaussian_rasterization"
    spec = importlib.util.find_spec("diff_gaussian_rasterization")
    if spec is None or spec.origin is None or Path(spec.origin).resolve() != expected / "__init__.py":
        raise RuntimeError(f"Expected renderer package in {expected}, found {spec}")
    import diff_gaussian_rasterization as rasterizer
    from diff_gaussian_rasterization import _C

    package = Path(rasterizer.__file__).resolve()
    extension = Path(_C.__file__).resolve()
    if package != expected / "__init__.py" or extension.parent != expected:
        raise RuntimeError(f"Wrong renderer import: package={package}, extension={extension}, expected={expected}")
    fields = rasterizer.GaussianRasterizationSettings._fields
    if ("kernel_beta" in fields) != controlled or "antialiasing" not in fields:
        raise RuntimeError(f"Unexpected settings for {'controlled' if controlled else 'original'}: {fields}")
    return rasterizer, package, extension


def evaluate(rasterizer, fixture, controlled, device):
    settings = {name: value.to(device) if torch.is_tensor(value) else value
                for name, value in fixture["settings"].items()}
    if controlled:
        settings["kernel_beta"] = 2
    render = rasterizer.GaussianRasterizer(rasterizer.GaussianRasterizationSettings(**settings))
    inputs = {name: value.to(device).detach().requires_grad_()
              for name, value in fixture["inputs"].items()}
    rgb, radii, depth = render(**inputs)
    height, width = settings["image_height"], settings["image_width"]
    expected_shapes = {"rgb": (3, height, width), "depth": (1, height, width),
                       "radii": (len(inputs["means3D"]),)}
    for name, value in (("rgb", rgb), ("depth", depth), ("radii", radii)):
        if tuple(value.shape) != expected_shapes[name]:
            raise RuntimeError(f"{name} shape {tuple(value.shape)} != {expected_shapes[name]}")
    visibility = radii > 0
    if not visibility.any() or not (depth > 0).any():
        raise RuntimeError("Fixture has no visible contribution")
    forward = {"rgb": rgb, "depth": depth, "radii": radii, "visibility": visibility}
    rgb_upstream = fixture["rgb_upstream"].to(device).contiguous()
    depth_upstream = fixture["depth_upstream"].to(device).contiguous()
    # Even the unused output receives an explicit dense zero tensor.
    objectives = {
        "rgb": (rgb_upstream, torch.zeros_like(depth_upstream)),
        "depth": (torch.zeros_like(rgb_upstream), depth_upstream),
        "combined": (rgb_upstream, depth_upstream),
    }
    backward = {}
    for objective, upstream in objectives.items():
        gradients = torch.autograd.grad(
            (rgb, depth), tuple(inputs.values()), upstream, retain_graph=objective != "combined"
        )
        backward[objective] = {name: grad.detach().cpu() for name, grad in zip(inputs, gradients)}
    return {"forward": {name: value.detach().cpu() for name, value in forward.items()},
            "backward": backward}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("original", "controlled"))
    parser.add_argument("build", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("repeats", type=int)
    args = parser.parse_args()
    controlled = args.role == "controlled"
    rasterizer, package, extension = load_renderer(args.build.resolve(), controlled)
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_properties(device)
    fixtures = torch.load(args.inputs, map_location="cpu", weights_only=True)
    results = {name: [evaluate(rasterizer, fixture, controlled, device) for _ in range(args.repeats)]
               for name, fixture in fixtures.items()}
    torch.save({
        "runtime": {"python": sys.executable, "conda_prefix": os.environ.get("CONDA_PREFIX"),
                    "conda_env": os.environ.get("CONDA_DEFAULT_ENV"), "package": str(package),
                    "extension": str(extension), "pytorch": str(torch.__version__),
                    "pytorch_cuda": torch.version.cuda, "gpu": gpu.name,
                    "compute_capability": [gpu.major, gpu.minor], "gpu_memory_bytes": gpu.total_memory},
        "results": results,
    }, args.output)


if __name__ == "__main__":
    main()
