"""Frozen development targets. No results are used to select formulas."""

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Target:
    family: str
    variant: str
    evaluate: Callable
    breakpoints: tuple = ()
    region: tuple = (-1.0, 1.0)

    @property
    def name(self):
        return f"{self.family}/{self.variant}"


def development_targets():
    targets = [
        Target("constant", "flat", lambda x: np.full_like(x, 0.6)),
        Target("affine", "ramp", lambda x: 0.45 + 0.25 * x),
        Target("polynomial", "quadratic", lambda x: 0.35 + 0.3 * x**2 + 0.1 * x),
        Target("trigonometric", "two_modes",
               lambda x: 0.5 + 0.18 * np.sin(np.pi * x) + 0.12 * np.cos(2 * np.pi * x)),
    ]
    edge = 0.13
    targets.append(Target("step", "sharp", lambda x: 0.2 + 0.6 * (x >= edge),
                          (edge,), (edge - 0.125, edge + 0.125)))
    width = 0.125

    def transition(x):
        t = np.clip((x - edge) / width + 0.5, 0, 1)
        return 0.2 + 0.6 * t**2 * (3 - 2*t)

    targets.append(Target("step", "smooth_transition", transition,
                          (edge - width/2, edge + width/2), (edge - 0.125, edge + 0.125)))
    for half_width in (1/32, 1/8):
        lo, hi = -0.19 - half_width, -0.19 + half_width
        targets.append(Target(
            "interval", f"half_width_{half_width:g}",
            lambda x, l=lo, h=hi: 0.2 + 0.6 * ((x >= l) & (x <= h)),
            (lo, hi), (lo, hi),
        ))
    for cycles in (2, 8, 16):
        targets.append(Target("texture", f"cycles_{cycles}",
                              lambda x, n=cycles: 0.5 + 0.3 * np.cos(np.pi*n*x + 0.37)))

    def heterogeneous(x):
        return np.where(x < -0.21, 0.42 + 0.17*x,
                        np.where(x < 0.36, 0.5 + 0.2*np.sin(8*np.pi*x + 0.37),
                                 0.35 + 0.45*(x >= 0.67)))

    targets.append(Target("heterogeneous", "piecewise", heterogeneous,
                          (-0.21, 0.36, 0.67), (-0.21, 0.36)))
    return tuple(targets)
