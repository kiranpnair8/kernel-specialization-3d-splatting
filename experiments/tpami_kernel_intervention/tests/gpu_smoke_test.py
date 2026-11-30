#!/usr/bin/env python3
"""Small CUDA forward/backward smoke test for beta=1,2,4.

Run only after building/installing the vendored rasterizer extension. This test
uses two synthetic primitives and does not require a scene dataset.
"""

from __future__ import annotations

import argparse
import math

import torch

from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

FINITE_DIFFERENCE_STEP = 5e-5
PARAMETER_CENTERS = {"opacity_value": 0.45, "covariance_xx": 0.035}


def settings(beta: int) -> GaussianRasterizationSettings:
    identity = torch.eye(4, dtype=torch.float32, device="cuda")
    return GaussianRasterizationSettings(
        image_height=32,
        image_width=32,
        tanfovx=1.0,
        tanfovy=1.0,
        bg=torch.zeros(3, dtype=torch.float32, device="cuda"),
        scale_modifier=1.0,
        viewmatrix=identity,
        projmatrix=identity,
        sh_degree=0,
        campos=torch.zeros(3, dtype=torch.float32, device="cuda"),
        prefiltered=False,
        debug=False,
        antialiasing=False,
        kernel_beta=beta,
    )


def inputs(opacity_value: float = 0.45, covariance_xx: float = 0.035) -> dict[str, torch.Tensor]:
    return {
        "means3D": torch.tensor(
            [[-0.12, 0.02, 2.0], [0.17, -0.08, 2.3]],
            dtype=torch.float32,
            device="cuda",
            requires_grad=True,
        ),
        "means2D": torch.zeros((2, 3), dtype=torch.float32, device="cuda", requires_grad=True),
        "colors_precomp": torch.tensor(
            [[0.9, 0.2, 0.1], [0.1, 0.4, 0.9]], dtype=torch.float32, device="cuda", requires_grad=True
        ),
        "opacities": torch.tensor(
            [[opacity_value], [0.35]], dtype=torch.float32, device="cuda", requires_grad=True
        ),
        "cov3D_precomp": torch.tensor(
            [[covariance_xx, 0.0, 0.0, 0.035, 0.0, 0.02], [0.04, 0.0, 0.0, 0.025, 0.0, 0.03]],
            dtype=torch.float32,
            device="cuda",
            requires_grad=True,
        ),
    }


def rgb_weights(image: torch.Tensor) -> torch.Tensor:
    return torch.linspace(0.2, 1.0, image.numel(), device=image.device).reshape_as(image)


def weighted_difference(plus: torch.Tensor, minus: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return ((plus.double() - minus.double()) * weights.double()).sum()


def render(
    beta: int,
    opacity_value: float = 0.45,
    covariance_xx: float = 0.035,
    backward: bool = False,
    *,
    label_primitives: bool = False,
):
    tensors = inputs(opacity_value, covariance_xx)
    if label_primitives:
        # Give each splat its own channel against black. Positive pixels in
        # that channel expose its contribution through the actual compositor.
        tensors["colors_precomp"] = torch.eye(3, device="cuda", dtype=torch.float32)[:2]
    image, radii, invdepth = GaussianRasterizer(settings(beta))(
        shs=None,
        scales=None,
        rotations=None,
        **tensors,
    )
    if backward:
        ((image * rgb_weights(image)).sum() + 0.01 * invdepth.sum()).backward()
    return image, radii, invdepth, tensors


@torch.no_grad()
def perturbed_renders(beta: int, parameter: str, step: float, *, label_primitives: bool = False):
    center = PARAMETER_CENTERS[parameter]
    return tuple(
        render(beta, label_primitives=label_primitives, **{parameter: center + sign * step})
        for sign in (1, -1)
    )


def combined_finite_difference(beta: int, parameter: str, step: float) -> float:
    (plus_image, _, plus_depth, _), (minus_image, _, minus_depth, _) = perturbed_renders(
        beta, parameter, step
    )
    rgb_delta = weighted_difference(plus_image, minus_image, rgb_weights(plus_image))
    depth_delta = weighted_difference(plus_depth, minus_depth, plus_depth.new_tensor(0.01))
    return ((rgb_delta + depth_delta) / (2 * step)).item()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--finite-difference-step", type=float, default=FINITE_DIFFERENCE_STEP)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this smoke test")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    outputs = {}
    for beta in (1, 2, 4):
        image, radii, invdepth, tensors = render(beta, backward=True)
        assert torch.isfinite(image).all() and torch.isfinite(invdepth).all()
        assert (radii > 0).all(), (beta, radii)
        for name, tensor in tensors.items():
            assert tensor.grad is not None, (beta, name)
            assert torch.isfinite(tensor.grad).all(), (beta, name)
        outputs[beta] = image.detach()
        print(
            f"beta={beta}: image_sum={image.sum().item():.8f}, "
            f"radii={radii.tolist()}, finite_forward_backward=PASS"
        )

    beta2_repeat = render(2)[0]
    if not torch.equal(outputs[2], beta2_repeat):
        raise AssertionError("beta=2 repeated forward pass was not bitwise deterministic")

    step = args.finite_difference_step
    for beta in (1, 2, 4):
        center = render(beta, backward=True)
        analytical_opacity = center[3]["opacities"].grad[0, 0].item()
        numerical_opacity = combined_finite_difference(beta, "opacity_value", step)
        if not math.isclose(analytical_opacity, numerical_opacity, rel_tol=5.0e-3, abs_tol=5.0e-3):
            raise AssertionError(
                f"beta={beta} opacity gradient mismatch: "
                f"analytical={analytical_opacity}, numerical={numerical_opacity}"
            )

        analytical_covariance = center[3]["cov3D_precomp"].grad[0, 0].item()
        numerical_covariance = combined_finite_difference(beta, "covariance_xx", step)
        if not math.isclose(analytical_covariance, numerical_covariance, rel_tol=2.0e-2, abs_tol=2.0e-2):
            raise AssertionError(
                f"beta={beta} covariance gradient mismatch: "
                f"analytical={analytical_covariance}, numerical={numerical_covariance}"
            )
        print(
            f"beta={beta} gradients: opacity=({analytical_opacity:.8f}, {numerical_opacity:.8f}), "
            f"cov_xx=({analytical_covariance:.8f}, {numerical_covariance:.8f}), PASS"
        )
    print("GPU smoke test PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
