"""Bounded 2D variable projection on immutable target-aware fitting nodes."""

from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from . import spatial2d as model
from .learned import CAP, KKT_TOL, MAX_WIDTH, MIN_WIDTH, OUTER_TOL, inner, projected_norm
from .quadrature2d import INTEGRATION_TOL, build_grid
from .run_stage6c1 import assess


def pack(centers, widths):
    return np.r_[np.ravel(centers), np.log(widths)]


def unpack(point):
    n = len(point)//3
    return point[:2*n].reshape(n, 2), np.exp(point[2*n:])


def bounds(n):
    return [(-1., 1.)]*(2*n) + [(np.log(MIN_WIDTH), np.log(MAX_WIDTH))]*n


def starts(n):
    if n not in (2, 4, 8):
        raise ValueError("Expected N=2, 4 or 8")
    nx, ny = (2, 1) if n == 2 else (2, 2) if n == 4 else (4, 2)
    lattice = np.column_stack([x.ravel() for x in np.meshgrid(
        -1+2*(np.arange(nx)+.5)/nx, -1+2*(np.arange(ny)+.5)/ny)])
    bank = [(f"lattice_{ratio:g}", None, pack(lattice, np.full(n, ratio*2/np.sqrt(n))))
            for ratio in (.25, .5)]
    for seed in range(6200, 6206):
        rng = np.random.default_rng(np.random.SeedSequence([seed, n]))
        bank.append((f"random_{seed}", seed, np.r_[rng.uniform(-1, 1, (n, 2)).ravel(),
                                                rng.uniform(np.log(MIN_WIDTH), np.log(MAX_WIDTH), n)]))
    return bank


class Reduced:
    def __init__(self, target, grid, beta):
        self.grid, self.beta = grid, beta
        self.scale = np.sqrt(grid.weights)
        self.values = target.evaluate(grid.points)
        self.response = self.scale*self.values

    def evaluate(self, point, gradient=True):
        centers, widths = unpack(point)
        atoms = model.basis(self.grid.points, centers, widths, self.beta, derivative=gradient)
        design = atoms[0] if gradient else atoms
        a = self.scale[:, None]*design
        coef, _, rank, singular, method, status, accepted, calls = inner(a, self.response, CAP)
        residual = design @ coef-self.values
        kkt = projected_norm(coef, a.T @ (self.scale*residual), [(-CAP, CAP)]*len(coef))
        analytic = None
        if gradient:
            _, dcenter, dwidth = atoms
            weighted = 2*self.grid.weights*residual
            analytic = np.r_[
                np.einsum("m,mni,n->ni", weighted, dcenter, coef[1:]).ravel(),
                (weighted @ dwidth)*coef[1:],
            ]
        feasible = accepted and kkt <= KKT_TOL and np.isfinite(coef).all() and np.max(np.abs(coef)) <= CAP+1e-10
        return dict(loss=float(self.grid.weights @ residual**2), gradient=analytic, point=point.copy(),
                    coefficients=coef, inner_kkt=kkt, inner_valid=bool(feasible),
                    inner_solver=method, inner_status=status, inner_rank=rank,
                    condition_number=float(singular[0]/singular[-1]) if singular[-1] > 0 else None,
                    coefficient_solver_calls=calls)


class EvaluationLimit(Exception):
    pass


def optimize(reduced, start, budget, method="reduced"):
    """Use the best KKT-valid evaluation, including unaccepted line trials."""
    begin = perf_counter()
    best, first = None, None
    calls, evaluations, invalid = 0, 0, 0
    history = []

    def function(point):
        nonlocal first, best, evaluations, calls, invalid
        if evaluations >= budget:
            raise EvaluationLimit
        row = reduced.evaluate(point, gradient=method == "reduced")
        evaluations += 1
        calls += row["coefficient_solver_calls"]
        if not row["inner_valid"]:
            # Preserve the incumbent. The returned derivative assumes a
            # valid inner minimizer and may not be used after this failure.
            invalid += 1
            raise ArithmeticError("coefficient KKT/feasibility check failed")
        if first is None:
            first = row
        if best is None or row["loss"] < best["loss"]:
            best = row
            history.append([evaluations, row["loss"]])
        return (row["loss"], row["gradient"]) if method == "reduced" else row["loss"]

    termination, message = "budget", "objective evaluation ceiling reached"
    try:
        options = ({"ftol": 1e-13, "gtol": 1e-8, "maxiter": budget, "maxls": 25} if method == "reduced"
                   else {"ftol": 1e-13, "xtol": 1e-7, "maxiter": budget})
        result = minimize(function, start, method="L-BFGS-B" if method == "reduced" else "Powell",
                          jac=method == "reduced", bounds=bounds(len(start)//3), options=options)
        termination = "converged" if result.success else "optimizer_stopped"
        message = str(result.message)
    except EvaluationLimit:
        pass
    except ArithmeticError as error:
        termination, message = "invalid_inner", str(error)
    diagnostics = 0
    if best is not None and best["gradient"] is None:
        diagnostic = reduced.evaluate(best["point"])
        diagnostics = 1
        calls += diagnostic["coefficient_solver_calls"]
        if diagnostic["inner_valid"]:
            best["gradient"] = diagnostic["gradient"]
        else:
            invalid += 1
    return best, first, dict(termination=termination, message=message, evaluations=evaluations,
                             diagnostic_evaluations=diagnostics, coefficient_solver_calls=calls,
                             invalid_inner_evaluations=invalid, optimizer_seconds=perf_counter()-begin,
                             improvement_trace=history)


def assess_fit(target, grid, beta, fit):
    centers, widths = unpack(fit["point"])
    audit = assess(target, beta, centers, widths, fit["coefficients"], grid, fit["loss"])
    # Start with the 6C.1 estimates. If only the uniform checks fail,
    # shift the convergence window up one level and retain both windows.
    if not audit["integration_passed"] and abs(audit["independent_gauss_mse"]-fit["loss"]) <= INTEGRATION_TOL:
        finest = {}
        for offset in (.125, .25):
            fresh = build_grid(target, centers, widths, cells=512, max_panel=None, offsets=(offset, .5-offset))
            finest[f"grid_512_{offset:g}"] = model.objective(fresh, target, centers, widths, beta, fit["coefficients"])
            audit["peak_evaluation_grid_storage_bytes"] = max(
                audit["peak_evaluation_grid_storage_bytes"], fresh.points.nbytes+fresh.weights.nbytes)
        recent = [audit["grid_256_0.125"], audit["grid_256_0.25"], *finest.values()]
        envelope = max(abs(audit["independent_gauss_mse"]-fit["loss"]),
                       max(abs(x-audit["independent_gauss_mse"]) for x in recent), max(recent)-min(recent))
        audit.update(**finest, revised_envelope=envelope, refined_integration_passed=envelope <= INTEGRATION_TOL)
    else:
        audit.update(revised_envelope=audit["envelope"], refined_integration_passed=audit["integration_passed"])
    pg = projected_norm(fit["point"], fit["gradient"], bounds(len(centers))) if fit["gradient"] is not None else None
    return dict(
        **audit, projected_gradient=pg, centers=centers.tolist(), half_widths=widths.tolist(),
        coefficients=fit["coefficients"].tolist(), inner_kkt=fit["inner_kkt"], inner_valid=fit["inner_valid"],
        inner_rank=fit["inner_rank"], condition_number=fit["condition_number"], inner_solver=fit["inner_solver"],
        numerical_valid=bool(audit["refined_integration_passed"]), n_parameters=4*len(centers)+1,
    )


def embed(smaller, count):
    centers = np.array(smaller["centers"], dtype=np.float64)
    widths = list(smaller["half_widths"])
    nodes = np.linspace(-.85, .85, 9)
    pool = np.column_stack([x.ravel() for x in np.meshgrid(nodes, nodes)])
    while len(centers) < count:
        distances = np.linalg.norm(pool[:, None, :]-centers, axis=2).min(axis=1)
        index = int(np.argmax(distances))
        centers = np.vstack([centers, pool[index]])
        widths.append(float(np.clip(distances[index]/2, MIN_WIDTH, MAX_WIDTH)))
    c = np.r_[smaller["coefficients"], np.zeros(count+1-len(smaller["coefficients"]))]
    return pack(centers, widths), c


def supplied(target, grid, beta, point, coefficients):
    centers, widths = unpack(point)
    loss, derivatives = model.objective(grid, target, centers, widths, beta, coefficients, gradient=True)
    kkt = projected_norm(coefficients, derivatives["coefficients"]/2, [(-CAP, CAP)]*len(coefficients))
    return dict(loss=loss, point=point, coefficients=coefficients, inner_kkt=kkt, inner_valid=kkt <= KKT_TOL,
                gradient=np.r_[derivatives["centers"].ravel(), derivatives["log_widths"]],
                inner_rank=None, condition_number=None, inner_solver="supplied")


def verify_embedding(target, grid, beta, smaller, point, coef):
    centers, widths = unpack(point)
    probe = np.linspace(-1, 1, 61)
    x = np.column_stack([a.ravel() for a in np.meshgrid(probe, probe)])
    old = model.predict(x, smaller["centers"], smaller["half_widths"], beta, smaller["coefficients"])
    new = model.predict(x, centers, widths, beta, coef)
    drift = float(np.max(np.abs(new-old)))
    assessment = assess_fit(target, grid, beta, supplied(target, grid, beta, point, coef))
    independent_delta = assessment["independent_gauss_mse"]-smaller["independent_gauss_mse"]
    return assessment, dict(
        prediction_drift=drift, independent_mse_drift=independent_delta,
        passed=bool(assessment["numerical_valid"] and drift <= 1e-12 and
                    abs(independent_delta) <= INTEGRATION_TOL),
    )
