"""Float64 full-support isotropic kernels and frozen-grid derivatives."""

import math

import numpy as np

from .learned import CAP, MAX_WIDTH, MIN_WIDTH, inner, projected_norm
from .numerics import BETAS, LOG2


def geometry(centers, widths, beta):
    center, width = np.asarray(centers, dtype=np.float64), np.asarray(widths, dtype=np.float64)
    if (beta not in BETAS or center.ndim != 2 or center.shape[1:] != (2,) or center.shape[0] == 0 or
            width.shape != (len(center),) or not np.isfinite(center).all() or not np.isfinite(width).all() or
            np.any(np.abs(center) > 1) or np.any(width < MIN_WIDTH) or np.any(width > MAX_WIDTH)):
        raise ValueError("Expected admissible centers (N,2), half-widths (N,), and beta")
    return center, width


def basis(points, centers, widths, beta, derivative=False):
    """The intercept is column zero. Derivatives use zero at exact coincidence."""
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
        raise ValueError("Expected finite sample coordinates (M,2)")
    centers, widths = geometry(centers, widths, beta)
    delta = p[:, None, :] - centers
    r2 = np.einsum("mni,mni->mn", delta, delta)
    exponent = LOG2 * (np.sqrt(r2)/widths)**beta
    atom = np.exp(-exponent)
    matrix = np.column_stack((np.ones(len(p)), atom))
    if not derivative:
        return matrix
    log_width = beta*exponent*atom
    factor = np.divide(log_width, r2, out=np.zeros_like(r2), where=r2 > 0)
    return matrix, factor[:, :, None]*delta, log_width


def coefficients_checked(values, count):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (count+1,) or not np.isfinite(values).all() or np.max(np.abs(values)) > CAP+1e-10:
        raise ValueError("Expected bounded intercept and amplitudes")
    return values


def predict(points, centers, widths, beta, coefficients):
    return basis(points, centers, widths, beta) @ coefficients_checked(coefficients, len(centers))


def objective(grid, target, centers, widths, beta, coefficients, gradient=False):
    coef = coefficients_checked(coefficients, len(centers))
    data = basis(grid.points, centers, widths, beta, derivative=gradient)
    design = data[0] if gradient else data
    residual = design @ coef - target.evaluate(grid.points)
    mse = float(grid.weights @ residual**2)
    if not gradient:
        return mse
    _, dcenter, dwidth = data
    weighted = 2*grid.weights*residual
    return mse, dict(
        coefficients=weighted @ design,
        centers=np.einsum("m,mni,n->ni", weighted, dcenter, coef[1:]),
        log_widths=(weighted @ dwidth)*coef[1:],
    )


def fit_linear(grid, target, centers, widths, beta):
    matrix = basis(grid.points, centers, widths, beta)
    values = target.evaluate(grid.points)
    scale = np.sqrt(grid.weights)
    a, y = matrix*scale[:, None], values*scale
    coef, _, rank, singular, method, status, valid, calls = inner(a, y, CAP)
    # The constant column supplies the exact global optimum for this
    # special linear problem, even if near-duplicate atoms lose digits
    # in the SVD coefficients. Preserve the dictionary rank diagnostics.
    if abs(values[0]) <= CAP and np.all(values == values[0]):
        coef = np.r_[values[0], np.zeros(len(centers))]
        method, status, valid = "constant_exact", 0, True
    residual = a @ coef-y
    kkt = projected_norm(coef, a.T @ residual, [(-CAP, CAP)]*len(coef))
    return dict(
        coefficients=coef, mse=float(residual @ residual), rank=rank,
        singular_values=singular, method=method, status=status,
        calls=calls, kkt=kkt, feasible=bool(np.isfinite(coef).all() and np.max(np.abs(coef)) <= CAP+1e-10),
        inner_valid=bool(valid and kkt <= 1e-9), parameter_count=4*len(centers)+1,
        matrix_bytes=matrix.nbytes+a.nbytes,
    )


def moments(beta, half_width):
    """Infinite-plane mass, and second moments under unit-mass normalization."""
    radius = half_width*LOG2**(-1/beta)
    mass = 2*math.pi*radius**2*math.gamma(2/beta)/beta
    radial_second = radius**2*math.gamma(4/beta)/math.gamma(2/beta)
    return mass, radial_second, radial_second/2
