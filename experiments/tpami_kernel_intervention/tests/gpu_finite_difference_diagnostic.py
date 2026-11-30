#!/usr/bin/env python3
"""Sweep perturbation sizes and report changes in the active splat/pixel pairs."""

import csv
import sys

import torch

from gpu_depth_gradient_regression import (
    analytical_depth_gradients,
    analytical_rgb_gradients,
    numerical_gradients,
)
from gpu_smoke_test import PARAMETER_CENTERS, perturbed_renders, render

STEPS = (1e-2, 1e-3, 5e-4, 1e-4, 5e-5, 1e-5)
TILE_SIZE = 16


def contribution_and_tile_masks(result):
    image, radii, _, tensors = result
    height, width = image.shape[-2:]
    # Identity projection in this fixture. Mirror the CUDA homogeneous
    # divide, ndc2Pix and getRect for these fixed projected centers.
    centers = tensors["means3D"][:, :2].cpu() / (1.0 + 1e-7)
    centers = ((centers + 1) * torch.tensor([width, height]) - 1) * 0.5
    tile_coverage = torch.zeros((len(radii), height, width), dtype=torch.bool)
    for index, ((x, y), radius) in enumerate(zip(centers.tolist(), radii.tolist())):
        if radius <= 0:
            continue
        x0 = max(0, int((x - radius) / TILE_SIZE)) * TILE_SIZE
        y0 = max(0, int((y - radius) / TILE_SIZE)) * TILE_SIZE
        x1 = min(width, int((x + radius + TILE_SIZE - 1) / TILE_SIZE) * TILE_SIZE)
        y1 = min(height, int((y + radius + TILE_SIZE - 1) / TILE_SIZE) * TILE_SIZE)
        tile_coverage[index, y0:y1, x0:x1] = True
    active = image[:len(radii)].cpu() > 0
    if (active & ~tile_coverage).any():
        raise RuntimeError("Observed a contribution outside the fixture's predicted tile coverage")
    return active, tile_coverage


def boundary_counts(center, endpoint):
    center_active, center_tiles = center
    endpoint_active, endpoint_tiles = endpoint
    active_changed = center_active ^ endpoint_active
    shared_tiles = center_tiles & endpoint_tiles
    # Both opacities stay below the cap and accumulated transmittance stays
    # above the early-exit threshold in this two-splat fixture. Membership
    # changes inside shared tiles therefore indicate alpha-cutoff crossings.
    return (
        int((active_changed & shared_tiles).sum()),
        int((active_changed & ~shared_tiles).sum()),
        int((center_tiles ^ endpoint_tiles).sum()),
    )


def relative_error_pct(analytical, numerical):
    return 100 * abs(numerical - analytical) / abs(analytical) if analytical else None


@torch.no_grad()
def labeled_center(beta):
    return contribution_and_tile_masks(render(beta, label_primitives=True))


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this diagnostic")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow([
        "beta", "parameter", "step", "depth_analytical", "depth_numerical", "depth_relative_error_pct",
        "rgb_analytical", "rgb_numerical", "rgb_relative_error_pct",
        "minus_alpha_flips", "plus_alpha_flips", "minus_active_tile_flips", "plus_active_tile_flips",
        "minus_tile_coverage_pixel_changes", "plus_tile_coverage_pixel_changes", "boundary_status",
    ])
    for beta in (1, 2, 4):
        depth_gradients = analytical_depth_gradients(beta, "expanded")
        rgb_gradients = analytical_rgb_gradients(beta, "expanded")
        center = labeled_center(beta)
        for index, parameter in enumerate(PARAMETER_CENTERS):
            for step in STEPS:
                depth, rgb = numerical_gradients(beta, parameter, step)
                plus, minus = perturbed_renders(beta, parameter, step, label_primitives=True)
                minus_alpha, minus_active_tile, minus_tiles = boundary_counts(
                    center, contribution_and_tile_masks(minus)
                )
                plus_alpha, plus_active_tile, plus_tiles = boundary_counts(
                    center, contribution_and_tile_masks(plus)
                )
                if minus_alpha or plus_alpha:
                    status = "alpha_cutoff_and_tile_support" if minus_tiles or plus_tiles else "alpha_cutoff"
                elif minus_tiles or plus_tiles:
                    status = "tile_support"
                else:
                    status = "no_boundary_change_observed"
                writer.writerow([
                    beta, parameter, step,
                    depth_gradients[index], depth, relative_error_pct(depth_gradients[index], depth),
                    rgb_gradients[index], rgb, relative_error_pct(rgb_gradients[index], rgb),
                    minus_alpha, plus_alpha, minus_active_tile, plus_active_tile,
                    minus_tiles, plus_tiles, status,
                ])


if __name__ == "__main__":
    main()
