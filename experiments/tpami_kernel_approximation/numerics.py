"""Shared float64 quadrature and kernel parameterization."""

from functools import lru_cache
from math import exp, lgamma, log

import numpy as np

BETAS = (1, 2, 4)
LOG2 = log(2)


def profile(x, beta, half_width):
    return np.exp(-LOG2 * (np.abs(x) / half_width) ** beta)


def moments(beta, half_width):
    """Integral mass and normalized central second moment on the real line."""
    unit = LOG2 ** (-1.0 / beta)
    mass = 2 * half_width * unit * exp(lgamma(1 / beta)) / beta
    variance = (half_width * unit) ** 2 * exp(lgamma(3 / beta) - lgamma(1 / beta))
    return mass, variance


@lru_cache
def legendre(order):
    return np.polynomial.legendre.leggauss(order)


def split_points(points):
    return np.unique(np.asarray(points, dtype=np.float64))


def gauss(points, order):
    """Nodes and physical integration weights on each segment."""
    points = split_points(points)
    left, right = points[:-1], points[1:]
    x, w = legendre(order)
    half = (right - left)[:, None] / 2
    return (((left + right)[:, None] / 2 + half * x).ravel(),
            (half * w).ravel())


def midpoint_grid(points, resolution, shift):
    """Independent split grid with paired offsets inside each physical cell."""
    points = split_points(points)
    density = resolution / (points[-1] - points[0])
    nodes, weights = [], []
    for left, right in zip(points[:-1], points[1:]):
        n = max(1, int(np.ceil((right - left) * density)))
        dx = (right - left) / n
        offsets = np.array([0.5 - shift, 0.5 + shift])
        nodes.append(left + (np.arange(n)[:, None] + offsets).ravel() * dx)
        weights.append(np.full(2 * n, dx / 2))
    return np.concatenate(nodes), np.concatenate(weights)
