"""Bounded 1D variable projection with analytic envelope gradients."""

from time import perf_counter

import numpy as np
from scipy.optimize import lsq_linear, minimize

from .numerics import LOG2, gauss, midpoint_grid, split_points
from .pilot import RCOND, geometry, weighted_system

MIN_WIDTH = 1 / 64
MAX_WIDTH = 1.0
CAP = 2.0
GRID_TOL = 1e-7
KKT_TOL = 1e-9
OUTER_TOL = 1e-5
INACTIVE_TOL = 1e-6
LATTICE_RATIOS = (0.5, 1.0, 2.0)
FITTING_ORDER = 20
FITTING_MAX_PANEL = 2 * MIN_WIDTH
FITTING_GRID = np.linspace(-1, 1, int(np.ceil(2 / FITTING_MAX_PANEL)) + 1)


def pack(centers, widths):
    return np.r_[centers, np.log(widths)]


def unpack(parameters):
    centers, log_widths = np.split(parameters, 2)
    return centers, np.exp(log_widths)


def bounds(count):
    return [(-1., 1.)] * count + [(np.log(MIN_WIDTH), np.log(MAX_WIDTH))] * count


def starts(count, seed=607, random_only=0, size=4):
    bank = []
    audit = []
    for ratio in LATTICE_RATIOS:
        centers, width = geometry(count, ratio)
        admissible = MIN_WIDTH <= width <= MAX_WIDTH and np.max(np.abs(centers)) <= 1
        audit.append(dict(n_primitives=count, width_ratio=ratio, half_width=width, admissible=bool(admissible)))
        if admissible and not random_only:
            bank.append((f"lattice_{ratio:g}", pack(centers, np.full(count, width))))
    rng = np.random.default_rng(np.random.SeedSequence([seed, count]))
    if not random_only and len(bank) > size:
        raise ValueError("Start count cannot omit an admissible lattice")
    while len(bank) < (random_only or size):
        centers = np.sort(rng.uniform(-1, 1, count))
        log_width = rng.uniform(np.log(MIN_WIDTH), np.log(MAX_WIDTH), count)
        bank.append((f"random_{seed}_{len(bank)}", np.r_[centers, log_width]))
    return bank, audit


def breaks(target, points, shoulders=True):
    centers, widths = unpack(points)
    split = np.r_[-1, target.breakpoints, target.region, centers, 1]
    if shoulders:
        edges = (centers[:, None] + widths[:, None] * np.array([-12, -4, -1, 1, 4, 12])).ravel()
        split = np.r_[split, edges[(edges > -1) & (edges < 1)]]
    return split_points(split)


def fitting_quadrature(target, points):
    """Resolve the target across the whole domain, splitting atom cusps too."""
    # The preset's shortest squared-residual target period is 1/16.
    # The common 1/32 panels also resolve widths down to 1/64. Include
    # center splits for every beta so matching geometry uses matching nodes.
    return gauss(np.r_[FITTING_GRID, breaks(target, points, shoulders=False)], FITTING_ORDER)


def basis(x, points, beta, derivative=False):
    centers, widths = unpack(points)
    delta = x[:, None] - centers
    r = np.abs(delta) / widths
    power = LOG2 * r ** beta
    phi = np.exp(-power)
    matrix = np.column_stack((np.ones(len(x)), phi))
    if not derivative:
        return matrix
    # At beta=1 and x=mu, use the symmetric zero subgradient. The
    # continuous objective is integrated on both sides of this point.
    dcenter = (LOG2 * beta * r ** (beta - 1) * np.sign(delta) / widths) * phi
    dlogwidth = (beta * power) * phi
    return matrix, dcenter, dlogwidth


def projected_norm(point, gradient, limits):
    lower, upper = np.asarray(limits).T
    active_lower = point <= lower + 1e-9
    active_upper = point >= upper - 1e-9
    residual = gradient.copy()
    residual[active_lower] = np.minimum(residual[active_lower], 0)
    residual[active_upper] = np.maximum(residual[active_upper], 0)
    return float(np.linalg.norm(residual, np.inf))


def inner(matrix, values, cap):
    coefficients, _, rank, singular = np.linalg.lstsq(matrix, values, rcond=RCOND)
    uncapped = coefficients
    if cap is None or np.max(np.abs(coefficients)) <= cap:
        return coefficients, uncapped, int(rank), singular, "svd", 0, True, 1
    limits = [(-cap, cap)] * matrix.shape[1]
    for calls, algorithm in enumerate(("bvls", "trf"), start=2):
        result = lsq_linear(matrix, values, bounds=(-cap, cap), method=algorithm,
                            tol=1e-12, max_iter=300)
        residual = matrix @ result.x - values
        error = projected_norm(result.x, matrix.T @ residual, limits)
        feasible = np.max(np.abs(result.x)) <= cap + 1e-10
        if feasible and error <= KKT_TOL:
            return result.x, uncapped, int(rank), singular, algorithm, int(result.status), True, calls
    return result.x, uncapped, int(rank), singular, algorithm, int(result.status), False, calls


def fit_geometry(target, points, beta, cap=CAP, *, quadrature=fitting_quadrature, coefficients=None):
    x, weights = quadrature(target, points)
    weights /= 2
    matrix, dc, dh = basis(x, points, beta, derivative=True)
    values = target.evaluate(x)
    a, y = weighted_system(matrix, values, weights)
    if coefficients is None:
        coef, uncapped, rank, singular, solver, status, valid, calls = inner(a, y, cap)
        svd_loss = float(np.linalg.norm(a @ uncapped - y)**2)
    else:
        coef = np.asarray(coefficients, dtype=np.float64).copy()
        singular = np.linalg.svd(a, compute_uv=False)
        rank = int(np.count_nonzero(singular > singular[0] * RCOND))
        solver, status, valid, calls, svd_loss = "supplied", 0, True, 0, None
    residual = matrix @ coef - values
    weighted = 2 * weights * residual
    gradient = np.r_[weighted @ dc, weighted @ dh] * np.tile(coef[1:], 2)
    kkt = projected_norm(coef, a.T @ (a @ coef - y), [(-cap, cap)] * len(coef)) if cap else 0.0
    feasible = bool(np.all(np.isfinite(np.r_[points, coef, gradient, residual])) and
                    (cap is None or np.max(np.abs(coef)) <= cap + 1e-10) and
                    all(lo-1e-12 <= x <= hi+1e-12 for x, (lo, hi) in zip(points, bounds(len(points)//2))))
    return dict(loss=float(weights @ residual**2), gradient=gradient, coefficients=coef,
                svd_loss=svd_loss, inner_rank=rank,
                singular_values=singular, inner_solver=solver, inner_status=status,
                inner_kkt=kkt, inner_valid=bool(valid and feasible and kkt <= KKT_TOL),
                feasible=feasible, coefficient_solver_calls=calls, geometry=points.copy())


class EvaluationBudget(Exception):
    pass


def optimize(target, beta, start, evaluations, cap=CAP, joint=False, gradient_free=False):
    """Retain any best valid point evaluated, including rejected trial steps."""
    start_time = perf_counter()
    limits = bounds(len(start) // 2)
    initial = fit_geometry(target, start, beta, cap)
    best = initial if initial["inner_valid"] else None
    evaluation_count = 1
    inner_calls = initial["coefficient_solver_calls"]
    history = []
    invalid = int(best is None)
    params = start
    if joint:
        params = np.r_[start, initial["coefficients"]]
        limits += [(-cap, cap)] * len(initial["coefficients"])
    first_reduced_call = True

    def objective(parameters):
        nonlocal evaluation_count, best, invalid, first_reduced_call, inner_calls
        if not joint and first_reduced_call and np.array_equal(parameters, start):
            first_reduced_call = False
            return initial["loss"], initial["gradient"]
        if evaluation_count >= evaluations:
            raise EvaluationBudget
        evaluation_count += 1
        if joint:
            geometry_ = parameters[:len(start)]
            coef = parameters[len(start):]
            x, weights = fitting_quadrature(target, geometry_)
            weights /= 2
            mat, dc, dh = basis(x, geometry_, beta, derivative=True)
            residual = mat @ coef - target.evaluate(x)
            weighted = 2 * weights * residual
            loss = float(weights @ residual**2)
            gradient = np.r_[np.r_[weighted @ dc, weighted @ dh] * np.tile(coef[1:], 2), weighted @ mat]
            if best is None or loss < best["loss"]:
                best = dict(loss=loss, gradient=gradient.copy(), coefficients=coef.copy(),
                            geometry=geometry_.copy())
                history.append([evaluation_count, loss])
            return loss, gradient
        row = fit_geometry(target, parameters, beta, cap)
        inner_calls += row["coefficient_solver_calls"]
        if not row["inner_valid"]:
            invalid += 1
            # Stop on an uncertified inner solution. Preserve the incumbent
            # and flag this restart rather than following an invalid gradient.
            raise ArithmeticError("inner solve failed KKT/feasibility check")
        if best is None or row["loss"] < best["loss"]:
            best = row
            history.append([evaluation_count, row["loss"]])
        return row["loss"], row["gradient"]

    termination, message = "budget", "hard objective evaluation budget exhausted"
    if best is not None:
        try:
            if gradient_free:
                result = minimize(lambda x: objective(x)[0], params, bounds=limits, method="Powell",
                                  options={"maxiter": evaluations, "ftol": 1e-13, "xtol": 1e-8})
            else:
                result = minimize(objective, params, jac=True, bounds=limits,
                                  method="SLSQP" if joint else "L-BFGS-B",
                                  options={"maxiter": evaluations, "ftol": 1e-13} |
                                  ({} if joint else {"gtol": 1e-8, "maxls": 30}))
            termination = "converged" if result.success else "optimizer_stopped"
            message = str(result.message)
        except EvaluationBudget:
            pass
        except ArithmeticError as error:
            termination, message = "inner_failure", str(error)
    else:
        termination, message = "inner_failure", "invalid initial coefficient solve"
    # Certify the joint diagnostic's incumbent with the exact inner solve too,
    # but distinguish and keep the raw joint objective for the solver comparison.
    joint_loss = None
    if joint and best is not None:
        joint_loss = float(best["loss"])
        joint_gradient = best["gradient"]
        joint_parameters = np.r_[best["geometry"], best["coefficients"]]
        if len(joint_gradient) == len(joint_parameters):
            joint_projected = projected_norm(joint_parameters, joint_gradient, limits)
        else:
            joint_projected = None
        raw = fit_geometry(target, best["geometry"], beta, cap, coefficients=best["coefficients"])
        polished = fit_geometry(target, best["geometry"], beta, cap)
        inner_calls += polished["coefficient_solver_calls"]
        invalid += int(not polished["inner_valid"])
        best = min((r for r in (initial, raw, polished) if r["feasible"]), key=lambda r: r["loss"])
    else:
        joint_projected = None
    return dict(best=best, initial=initial, evaluations=evaluation_count, evaluation_budget=evaluations,
                termination=termination, message=message, invalid_inner_evaluations=invalid,
                coefficient_solver_calls=inner_calls,
                seconds=perf_counter() - start_time, improvements=history,
                joint_raw_loss=joint_loss, joint_projected_gradient=joint_projected)


def assess(target, beta, fit, cap=CAP):
    points, coefficients = fit["geometry"], fit["coefficients"]
    edges = breaks(target, points)
    shifted = np.r_[edges, edges[:-1] + 0.37 * np.diff(edges)]
    x, weights = gauss(shifted, 64)
    mat = basis(x, points, beta)
    pred = mat @ coefficients
    residual2 = (pred - target.evaluate(x))**2
    refined = float(weights @ residual2 / 2)
    region = (x > target.region[0]) & (x < target.region[1])
    region_mse = float(weights[region] @ residual2[region] / (target.region[1] - target.region[0]))

    def fine(resolution, offset):
        sample, w = midpoint_grid(edges, resolution, offset)
        return float(w @ (basis(sample, points, beta) @ coefficients - target.evaluate(sample))**2 / 2)

    fine_loss, coarse_loss, shifted_loss = fine(16384, .25), fine(8192, .25), fine(16384, .125)
    envelope = max(abs(refined - v) for v in (fit["loss"], fine_loss, coarse_loss, shifted_loss))
    absolute_components = weights @ (np.abs(mat) @ np.abs(coefficients))
    cancellation = 1 - (weights @ np.abs(pred) / absolute_components) if absolute_components else 0.
    centers, widths = unpack(points)
    active = np.abs(coefficients[1:]) > INACTIVE_TOL
    frequency = int(target.variant.rsplit("_", 1)[1]) if target.family == "texture" else None
    feature_width = (target.region[1] - target.region[0]) if target.family == "interval" else (
        target.breakpoints[-1] - target.breakpoints[0] if len(target.breakpoints) == 2 and
        target.family == "step" else None)
    nearest = np.abs(centers[active, None] - centers[active])
    np.fill_diagonal(nearest, np.inf)
    spacing = nearest.min(axis=1) if np.count_nonzero(active) > 1 else np.full(np.count_nonzero(active), np.inf)
    ratios = [float(width / gap) if gap > 0 and np.isfinite(gap) else None
              for width, gap in zip(widths[active], spacing)]
    return dict(
        training_mse=fit["loss"], integrated_mse=refined, fine_grid_mse=fine_loss,
        shifted_grid_mse=shifted_loss, coarse_grid_mse=coarse_loss, region_mse=region_mse,
        grid_envelope=envelope, grid_sensitive=envelope > GRID_TOL,
        centers=centers.tolist(), half_widths=widths.tolist(), coefficients=coefficients.tolist(),
        coefficient_l2=float(np.linalg.norm(coefficients)), cancellation_fraction=float(max(0., cancellation)),
        n_inactive=int(np.count_nonzero(~active)), n_active_coeff_bounds=int(np.count_nonzero(
            np.isclose(np.abs(coefficients), cap, atol=1e-9, rtol=0))),
        n_center_bounds=int(np.count_nonzero(np.isclose(np.abs(centers), 1, atol=1e-8, rtol=0))),
        n_width_bounds=int(np.count_nonzero(np.isclose(widths, MIN_WIDTH, atol=1e-8, rtol=0) |
                                           np.isclose(widths, MAX_WIDTH, atol=1e-8, rtol=0))),
        width_to_nearest_active_spacing=ratios,
        feature_width_to_active_half_width=[float(feature_width / h) for h in widths[active]]
        if feature_width else None,
        active_half_width_to_wavelength=[float(h * frequency / 2) for h in widths[active]]
        if frequency else None,
        projected_gradient=projected_norm(points, fit["gradient"], bounds(len(centers))),
        singular_values=fit["singular_values"].tolist(), inner_rank=fit["inner_rank"],
        condition_number=float(fit["singular_values"][0] / fit["singular_values"][-1])
        if fit["singular_values"][-1] > 0 else None,
        inner_solver=fit["inner_solver"], inner_status=fit["inner_status"],
        inner_kkt=fit["inner_kkt"], inner_valid=fit["inner_valid"], svd_training_mse=fit["svd_loss"],
        feasible=fit["feasible"],
    )
