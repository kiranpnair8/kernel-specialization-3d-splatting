"""Frozen Stage 6B fits evaluated with a deterministic convergence check."""

import math

import mpmath
import numpy as np
from scipy.integrate import quad

from . import learned as ld
from .numerics import gauss, midpoint_grid

OFFSETS = (.25, .125)
BASE_GRID = 8192
MAX_GRID = 131072
# Replaying a stored float64 estimate is a provenance check, not the MSE gate.
REPLAY_ATOL = 5e-13
ADAPTIVE_ATOL = 1e-10
OLD_FIELDS = ("training_mse", "integrated_mse", "fine_grid_mse",
              "shifted_grid_mse", "coarse_grid_mse", "grid_envelope")


def mse(target, point, coefficients, beta, nodes, weights):
    residual = ld.basis(nodes, point, beta) @ coefficients - target.evaluate(nodes)
    return float(weights @ residual**2 / 2)


def evaluate(target, beta, fit, max_grid=MAX_GRID, full_sweep=False):
    """Replay old estimates, then require agreement at two consecutive resolutions."""
    point = ld.pack(fit["centers"], fit["half_widths"])
    coefficients = np.asarray(fit["coefficients"], dtype=np.float64)
    edges = ld.breaks(target, point)
    shifted = np.r_[edges, edges[:-1] + .37*np.diff(edges)]
    training = mse(target, point, coefficients, beta, *ld.fitting_quadrature(target, point))
    integrated = mse(target, point, coefficients, beta, *gauss(shifted, 64))
    levels = {}
    count = BASE_GRID
    decision = None
    while True:
        levels[count] = [mse(target, point, coefficients, beta, *midpoint_grid(edges, count, offset))
                         for offset in OFFSETS]
        if count >= 2*BASE_GRID:
            window = levels[count//2] + levels[count]
            # Compare both offsets on both resolutions with refined Gauss.
            # Also test pairwise agreement among the four grid estimates.
            envelope = max(abs(training-integrated), max(abs(x-integrated) for x in window),
                           max(window)-min(window))
            if decision is None and (envelope <= ld.GRID_TOL or count == max_grid):
                decision = (count, envelope)
            if (decision is not None and not full_sweep) or count == max_grid:
                break
        count *= 2
    old = dict(training_mse=training, integrated_mse=integrated,
               fine_grid_mse=levels[2*BASE_GRID][0], shifted_grid_mse=levels[2*BASE_GRID][1],
               coarse_grid_mse=levels[BASE_GRID][0])
    old["grid_envelope"] = max(abs(v-integrated) for v in old.values())
    original = {field: fit[field] for field in OLD_FIELDS}
    replay_error = max(abs(v-old[k]) for k, v in original.items())
    old_sensitive = old["grid_envelope"] > ld.GRID_TOL
    verdict_matches = (old_sensitive == fit["grid_sensitive"] or
                       abs(old["grid_envelope"]-ld.GRID_TOL) <= REPLAY_ATOL)
    # Retain the physical parameters precisely as recorded in the input.
    return dict(
        centers=fit["centers"], half_widths=fit["half_widths"], coefficients=fit["coefficients"],
        historical_grid_sensitive=fit["grid_sensitive"], historical_estimates=original,
        replayed_historical_estimates=old, replay_max_abs_difference=replay_error,
        historical_replay_passed=replay_error <= REPLAY_ATOL and verdict_matches,
        grid_levels={str(k): v for k, v in levels.items()}, refined_resolution=decision[0],
        refined_grid_envelope=decision[1], refined_grid_sensitive=decision[1] > ld.GRID_TOL,
        integrated_mse=integrated,
    )


def independent_residual(target, fit, beta):
    """Scalar implementation with compensated summation and physical saved widths."""
    centers, widths, coefficients = (fit[k] for k in ("centers", "half_widths", "coefficients"))

    def residual(x):
        terms = (a*math.exp(-math.log(2.)*(abs(x-center)/width)**beta)
                 for center, width, a in zip(centers, widths, coefficients[1:]))
        return math.fsum([coefficients[0], *terms, -float(target.evaluate(x))])

    return residual


def independent_check(target, fit, beta):
    residual = independent_residual(target, fit, beta)
    centers = fit["centers"]
    # Always split at target jumps and atom centers. Add width-scaled probe
    # points for the local error report, without using them in adaptive integration.
    splits = sorted({x for x in (*target.breakpoints, *centers) if -1 < x < 1})
    adaptive, error = quad(lambda x: residual(x)**2/2, -1., 1., points=splits,
                           epsabs=1e-13, epsrel=1e-12, limit=1000)
    point = ld.pack(centers, fit["half_widths"])
    edges = ld.breaks(target, point)
    panels = []
    for left, right in zip(edges[:-1], edges[1:]):
        integral, _ = quad(lambda x: residual(x)**2/2, left, right, epsabs=1e-14,
                           epsrel=1e-12, limit=200)
        n = max(1, math.ceil((right-left)*16384/2))
        dx = (right-left)/n
        weights = np.full(2*n, dx/2)
        measured = [mse(target, point, fit["coefficients"], beta, left + dx *
                        (np.arange(n)[:, None] + np.array([.5-offset, .5+offset])).ravel(), weights)
                    for offset in OFFSETS]
        panels.append(dict(left=float(left), right=float(right), adaptive_contribution=integral,
                           fine_error=measured[0]-integral, shifted_error=measured[1]-integral,
                           residual_at_midpoint=residual((left+right)/2),
                           center_endpoint=left in centers or right in centers,
                           target_breakpoint_endpoint=left in target.breakpoints or right in target.breakpoints))
    interiors = [edges[:-1]+fraction*np.diff(edges) for fraction in (.001, .5, .999)]
    probes = np.unique(np.concatenate([edges, *interiors]))
    builtin = ld.basis(np.array(probes), point, beta) @ fit["coefficients"]-target.evaluate(np.array(probes))
    with mpmath.workdps(60):
        c, h, a = ([mpmath.mpf(x) for x in fit[k]] for k in ("centers", "half_widths", "coefficients"))
        shifts = []
        for x, ordinary in zip(probes, builtin):
            precise = mpmath.fsum([a[0], *(coef*mpmath.exp(-mpmath.log(2)*(abs(mpmath.mpf(x)-u)/w)**beta)
                                          for u, w, coef in zip(c, h, a[1:])),
                                   -mpmath.mpf(float(target.evaluate(x)))])
            shifts.append(abs(float(precise)-ordinary))
    return dict(adaptive_mse=adaptive, adaptive_error_estimate=error,
                max_probe_residual_float64_difference=float(max(shifts)),
                closest_center_spacing=float(min(np.diff(sorted(centers)))) if len(centers) > 1 else None,
                panels=panels)
