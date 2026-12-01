"""Matched linear approximation, solver audit and pairwise numerical checks."""

from itertools import combinations

import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import lsq_linear

from .numerics import BETAS, gauss, midpoint_grid, profile, split_points
from .targets import development_targets

BUDGETS = (1, 2, 4, 8, 16)
WIDTH_RATIOS = (0.5, 1.0, 2.0)
RCOND = 1e-12
SOLVER_ATOL = 1e-11
GRID_ATOL = 1e-7
COEFFICIENT_CAP = 2.0
BOUNDED_TARGETS = {"step/sharp", "texture/cycles_8"}


def geometry(count, ratio):
    spacing = 2.0 / count
    return -1 + (np.arange(count) + 0.5) * spacing, ratio * spacing


def design(x, centers, half_width, beta):
    z = profile(x[:, None] - centers, beta, half_width)
    return np.column_stack((np.ones(len(x)), z))


def weighted_system(matrix, values, weights):
    scale = np.sqrt(weights / np.sum(weights))
    return matrix * scale[:, None], values * scale


def integrate_fit(matrix, values, weights, coefficients):
    prediction = matrix @ coefficients
    return float(np.average((prediction - values)**2, weights=weights))


def bounded_solution(matrix, response):
    candidates = []
    for method in ("bvls", "trf"):
        result = lsq_linear(matrix, response, bounds=(-COEFFICIENT_CAP, COEFFICIENT_CAP),
                            method=method, tol=1e-12, max_iter=300)
        gradient = matrix.T @ (matrix @ result.x - response)
        at_lower = result.x <= -COEFFICIENT_CAP + 1e-9
        at_upper = result.x >= COEFFICIENT_CAP - 1e-9
        gradient[at_lower] = np.minimum(gradient[at_lower], 0)
        gradient[at_upper] = np.maximum(gradient[at_upper], 0)
        violation = float(np.max(np.abs(gradient)))
        feasible = bool(np.max(np.abs(result.x)) <= COEFFICIENT_CAP + 1e-10)
        candidates.append((result, method, violation, feasible))
        # Convex quadratic. Check the box and KKT conditions directly,
        # independent of the solver's termination label.
        if feasible and violation < 1e-9:
            return candidates[-1]
    return min(candidates, key=lambda item: (not item[3], item[2]))


def score_case(target, count, ratio, beta):
    centers, width = geometry(count, ratio)
    grid = split_points(np.r_[-1, centers, target.breakpoints, target.region, 1])
    # An extra shifted split moves the Gauss nodes without crossing a
    # discontinuity or the cusp of a beta-1 column.
    shifted = split_points(np.r_[grid, grid[:-1] + 0.37*np.diff(grid)])

    def sample(nodes, weights):
        return nodes, design(nodes, centers, width, beta), target.evaluate(nodes), weights

    _, fit, y, w = sample(*gauss(grid, 48))
    matrix, response = weighted_system(fit, y, w)
    coefficients, _, rank, singular = np.linalg.lstsq(matrix, response, rcond=RCOND)
    qr, _, qr_rank, _ = lstsq(matrix, response, cond=RCOND, lapack_driver="gelsy")
    refined, eval_matrix, eval_y, eval_w = sample(*gauss(shifted, 64))
    refined_a, refined_y = weighted_system(eval_matrix, eval_y, eval_w)
    refined_coefs, _, refined_rank, _ = np.linalg.lstsq(refined_a, refined_y, rcond=RCOND)
    loss = integrate_fit(eval_matrix, eval_y, eval_w, coefficients)
    fit_loss = integrate_fit(fit, y, w, coefficients)
    qr_loss = integrate_fit(eval_matrix, eval_y, eval_w, qr)
    refined_fit_loss = integrate_fit(eval_matrix, eval_y, eval_w, refined_coefs)

    def fine(resolution, shift):
        _, mat, val, weights = sample(*midpoint_grid(grid, resolution, shift))
        return integrate_fit(mat, val, weights, coefficients)

    fine_loss = fine(16384, 0.25)
    fine_coarse = fine(8192, 0.25)
    fine_shift = fine(16384, 0.125)
    region = (refined > target.region[0]) & (refined < target.region[1])
    pred = eval_matrix @ coefficients
    contributions = np.abs(eval_matrix) @ np.abs(coefficients)
    total_abs_terms = np.average(contributions, weights=eval_w)
    summed_abs = np.average(np.abs(pred), weights=eval_w)
    solver_delta = max(abs(qr_loss - loss), abs(refined_fit_loss - loss))
    grid_delta = max(abs(fit_loss - loss), abs(fine_loss - loss), abs(fine_shift - loss),
                     abs(fine_loss - fine_coarse))
    integration_ok = bool(grid_delta <= GRID_ATOL)
    solver_ok = bool(solver_delta <= SOLVER_ATOL and rank == qr_rank == refined_rank)
    record = dict(
        target=target.name, family=target.family, variant=target.variant, n_primitives=count,
        beta=beta, width_ratio=ratio, half_maximum_width=width, center_spacing=2.0/count,
        region=list(target.region), region_fraction=(target.region[1] - target.region[0])/2,
        integrated_mse=loss, fitting_mse=fit_loss, independent_fine_grid_mse=fine_loss,
        fine_grid_coarse_mse=fine_coarse, fine_grid_shifted_mse=fine_shift,
        region_mse=integrate_fit(eval_matrix[region], eval_y[region], eval_w[region], coefficients),
        qr_mse=qr_loss, refined_fit_mse=refined_fit_loss, rank=int(rank), qr_rank=int(qr_rank),
        refined_fit_rank=int(refined_rank), n_parameters=len(coefficients),
        singular_values=singular.tolist(), condition_number=float(singular[0] / singular[-1]),
        coefficients=coefficients.tolist(), coefficient_l1=float(np.linalg.norm(coefficients, 1)),
        coefficient_l2=float(np.linalg.norm(coefficients, 2)),
        coefficient_max_abs=float(np.max(np.abs(coefficients))),
        mean_absolute_component_sum=float(total_abs_terms),
        cancellation_fraction=float(max(0, 1 - summed_abs / total_abs_terms)) if total_abs_terms else 0.0,
        max_solver_mse_difference=solver_delta, max_grid_mse_difference=grid_delta,
        integration_ok=integration_ok, solver_ok=solver_ok,
    )
    bounded = None
    if target.name in BOUNDED_TARGETS and count in (8, 16) and ratio in (1.0, 2.0):
        result, method, violation, feasible = bounded_solution(matrix, response)
        bounded_loss = integrate_fit(eval_matrix, eval_y, eval_w, result.x)
        bounded = dict(
            target=target.name, n_primitives=count, width_ratio=ratio, beta=beta,
            coefficient_cap=COEFFICIENT_CAP, bounded_mse=bounded_loss, unconstrained_mse=loss,
            mse_change=bounded_loss-loss,
            n_bound_active=int(np.count_nonzero(np.abs(result.x) >= COEFFICIENT_CAP - 1e-9)),
            solver=method, solver_status=int(result.status), solver_reported_optimality=float(result.optimality),
            kkt_violation=violation,
            passed=bool(feasible and violation < 1e-9 and bounded_loss >= loss - SOLVER_ATOL),
        )
    return record, bounded


def comparisons(rows):
    gaps = []
    for left, right in combinations(rows, 2):
        delta = left["integrated_mse"] - right["integrated_mse"]
        # Observed quadrature and solver discrepancies, not certified bounds.
        envelope = sum(r["max_grid_mse_difference"] + r["max_solver_mse_difference"]
                       for r in (left, right))
        resolved = (all(r["solver_ok"] and r["integration_ok"] for r in (left, right))
                    and abs(delta) > max(envelope, 1e-12))
        gaps.append(dict(
            target=left["target"], n_primitives=left["n_primitives"], width_ratio=left["width_ratio"],
            left_beta=left["beta"], right_beta=right["beta"], delta_mse=delta,
            numerical_envelope=envelope, comparison_status="resolved" if resolved else "unresolved",
            preferred_beta=min((left, right), key=lambda r: r["integrated_mse"])["beta"] if resolved else None,
        ))
    ordering = sorted(rows, key=lambda r: r["integrated_mse"])
    unbeaten = set(BETAS)
    for gap in gaps:
        if gap["preferred_beta"] is not None:
            loser = gap["right_beta"] if gap["preferred_beta"] == gap["left_beta"] else gap["left_beta"]
            unbeaten.discard(loser)
    ranking = dict(
        target=rows[0]["target"], n_primitives=rows[0]["n_primitives"], width_ratio=rows[0]["width_ratio"],
        raw_mse_order=[r["beta"] for r in ordering], numerically_undefeated_betas=sorted(unbeaten),
        fully_resolved=all(r["comparison_status"] == "resolved" for r in gaps),
    )
    return gaps, ranking


def run(progress=print):
    records, bounded, gaps, rankings = [], [], [], []
    for target in development_targets():
        for count in BUDGETS:
            for ratio in WIDTH_RATIOS:
                cases = [score_case(target, count, ratio, beta) for beta in BETAS]
                rows = [result[0] for result in cases]
                records.extend(rows)
                bounded.extend(result for _, result in cases if result is not None)
                local_gaps, ordering = comparisons(rows)
                gaps.extend(local_gaps)
                rankings.append(ordering)
        progress(f"Completed {target.name}")
    return records, bounded, gaps, rankings
