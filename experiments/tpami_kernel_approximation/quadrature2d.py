"""Square integration by deterministic target-aware tensor-product slicing."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad

from .numerics import gauss, midpoint_grid

INTEGRATION_TOL = 1e-5
PRACTICAL_MARGIN = 1e-4


@dataclass(frozen=True)
class Grid:
    points: np.ndarray
    weights: np.ndarray  # normalized by domain area, not by measured mass


def axis_knots(extra, max_panel=None):
    uniform = np.linspace(-1, 1, int(np.ceil(2/max_panel))+1) if max_panel else [-1, 1]
    q = np.r_[uniform, extra]
    return np.unique(q[(q >= -1) & (q <= 1)])


def geometry_breaks(centers, widths):
    if centers is None:
        return np.empty((0, 2))
    centers = np.asarray(centers, dtype=np.float64)
    h = np.asarray(widths, dtype=np.float64)
    return np.vstack((centers, centers - 2*h[:, None], centers + 2*h[:, None]))


def build_grid(target, centers=None, widths=None, *, order=8, max_panel=1/16, transpose=False,
               boundary_aware=True, cells=None, offsets=(.25, .25)):
    """Tensor Gauss or split composite two-offset evaluation on each slice.

    Geometry breakpoints are frozen with the resulting grid, which can be
    reused for fitting and fixed-node objective derivative tests.
    """
    if max_panel is not None and max_panel <= 0:
        raise ValueError("Maximum panel width must be positive")
    extra = geometry_breaks(centers, widths)
    if transpose:
        extra = extra[:, ::-1]
    outer_breaks = target.sweep_breaks(transpose) if boundary_aware else []
    x_knots = axis_knots(np.r_[extra[:, 0], outer_breaks], max_panel)
    y_base = axis_knots(extra[:, 1], max_panel)

    def rule(edges, axis):
        return gauss(edges, order) if cells is None else midpoint_grid(edges, cells, offsets[axis])

    xs, xw = rule(x_knots, 0)
    points, weights = [], []
    for x, w in zip(xs, xw):
        y_knots = axis_knots(np.r_[y_base, target.slice_roots(x, transpose)]) if boundary_aware else y_base
        ys, yw = rule(y_knots, 1)
        points.append(np.column_stack((np.full(len(ys), x), ys)))
        weights.append(w * yw/4)
    z = np.concatenate(points)
    return Grid(z[:, ::-1].copy() if transpose else z, np.concatenate(weights))


def adaptive_integral(target, function, centers=None, widths=None):
    """Independent adaptive cross-check. Split at contours and atom locations."""
    extra = geometry_breaks(centers, widths)
    x_knots = axis_knots(np.r_[extra[:, 0], target.sweep_breaks()])
    inner_errors = []

    def section(x):
        knots = axis_knots(np.r_[extra[:, 1], target.slice_roots(x)])
        value, error = quad(lambda y: function(float(x), float(y)), -1, 1, points=knots[1:-1],
                            epsabs=2e-10, epsrel=2e-9, limit=160)
        inner_errors.append(error)
        return value

    value, error = quad(section, -1, 1, points=x_knots[1:-1], epsabs=2e-9, epsrel=2e-8, limit=200)
    return value/4, (error+2*max(inner_errors))/4
