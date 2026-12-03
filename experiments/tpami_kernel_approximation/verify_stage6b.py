"""Independent search, gradient and joint-fit checks for Stage 6B."""

from itertools import product

import numpy as np

from .learned import CAP, GRID_TOL, MIN_WIDTH, assess, fit_geometry, optimize, pack, starts
from .numerics import BETAS

SEARCH_TARGETS = ("polynomial/quadratic", "step/sharp")
JOINT_TARGETS = ("step/sharp", "texture/cycles_8")


def derivative_checks(targets):
    fixtures = (
        ("polynomial/quadratic", pack([-.39, .31], [.23, .45])),
        ("step/sharp", pack([-.31, -.30], [.8, .8])),
        ("texture/cycles_8", pack([-.22, .36], [MIN_WIDTH*1.1, .081])),
        ("texture/cycles_16", pack([.125, .43], [MIN_WIDTH*1.01, MIN_WIDTH*1.05])),
    )
    step = 2e-6
    rows = []
    for (name, point), beta in product(fixtures, BETAS):
        target = targets[name]
        base = fit_geometry(target, point, beta)

        def active(fit):
            coef = fit["coefficients"]
            return tuple(np.where(np.abs(coef) >= CAP-1e-8, np.sign(coef), 0))

        for axis in range(len(point)):
            delta = np.eye(len(point))[axis] * step
            minus, plus = (fit_geometry(target, point + displacement, beta)
                           for displacement in (-delta, delta))
            if not all(fit["inner_valid"] for fit in (base, minus, plus)):
                raise RuntimeError("Invalid inner fit in gradient fixture")
            transitioned = not active(minus) == active(base) == active(plus)
            numeric = (plus["loss"] - minus["loss"]) / (2*step)
            analytic = float(base["gradient"][axis])
            absolute = abs(numeric - analytic)
            rows.append(dict(
                target=name, beta=beta, coordinate=axis, step=step, analytical=analytic,
                finite_difference=numeric, absolute_error=absolute,
                active_bounds=int(np.count_nonzero(active(base))), active_set_changed=transitioned,
                status="transition" if transitioned else (
                    "passed" if absolute <= 2e-8 + 2e-5 * abs(numeric) else "failed"),
            ))
    return rows


def dense_search(target, beta):
    """Best discrete candidate using fixed coarse grid and local grid refinements."""
    centers = np.linspace(-1, 1, 61)
    log_widths = np.linspace(np.log(MIN_WIDTH), 0, 33)
    visited = {}
    coefficient_solver_calls = 0

    def sample(c, w):
        nonlocal coefficient_solver_calls
        for center, width in product(c, w):
            key = (float(center), float(width))
            if key not in visited:
                fit = fit_geometry(target, np.asarray(key), beta)
                coefficient_solver_calls += fit["coefficient_solver_calls"]
                if not fit["inner_valid"]:
                    raise RuntimeError(f"Invalid N=1 inner fit at {key}")
                visited[key] = fit["loss"]

    sample(centers, log_widths)
    best_coarse = min(visited, key=visited.get)
    dc, dw = centers[1] - centers[0], log_widths[1] - log_widths[0]
    # Refine three separated basins so refinement is not tied to a unique winner.
    selected = []
    for point in sorted(visited, key=visited.get):
        if all(abs(point[0] - other[0]) >= 2.1*dc or abs(point[1] - other[1]) >= 2.1*dw
               for other in selected):
            selected.append(point)
        if len(selected) == 3:
            break
    for c, w in selected:
        sample(np.linspace(max(-1, c-dc), min(1, c+dc), 13),
               np.linspace(max(log_widths[0], w-dw), min(0, w+dw), 13))
    center, log_width = min(visited, key=visited.get)
    fit = fit_geometry(target, np.array([center, log_width]), beta)
    assessment = assess(target, beta, fit)
    assessment["search_coefficient_solver_calls"] = coefficient_solver_calls + fit["coefficient_solver_calls"]
    return visited[best_coarse], len(visited), assessment


def run(targets, progress=print):
    gradients = derivative_checks(targets)
    searches = []
    for target_name, beta in product(SEARCH_TARGETS, BETAS):
        target = targets[target_name]
        coarse_loss, evaluations, discrete = dense_search(target, beta)
        fits = [optimize(target, beta, x, 120)["best"] for _, x in starts(1)[0]]
        best = assess(target, beta, min(fits, key=lambda r: r["loss"]))
        delta = best["integrated_mse"] - discrete["integrated_mse"]
        searches.append(dict(
            target=target_name, beta=beta, coarse_mse=coarse_loss, search_evaluations=evaluations,
            discrete_refined_mse=discrete["integrated_mse"], discrete_centers=discrete["centers"],
            discrete_half_widths=discrete["half_widths"], optimized_mse=best["integrated_mse"],
            optimized_centers=best["centers"], optimized_half_widths=best["half_widths"],
            optimizer_minus_discrete=delta, grid_sensitive=best["grid_sensitive"] or discrete["grid_sensitive"],
            agrees_with_or_beats_search=delta <= GRID_TOL,
        ))
        progress(f"N=1 independent search: {target_name}, beta={beta}")
    joints = []
    for target_name, beta in product(JOINT_TARGETS, BETAS):
        target = targets[target_name]
        bank = starts(2)[0]
        reduced = [optimize(target, beta, x, 120) for _, x in bank]
        joint = [optimize(target, beta, x, 240, joint=True) for _, x in bank]
        for (label, _), variable, direct in zip(bank, reduced, joint):
            vfit = assess(target, beta, variable["best"])
            dfit = assess(target, beta, direct["best"])
            joints.append(dict(
                target=target_name, beta=beta, start=label, reduced_mse=vfit["integrated_mse"],
                joint_polished_mse=dfit["integrated_mse"], joint_raw_training_mse=direct["joint_raw_loss"],
                joint_minus_reduced=dfit["integrated_mse"]-vfit["integrated_mse"],
                joint_termination=direct["termination"], joint_projected_gradient=direct["joint_projected_gradient"],
                reduced_termination=variable["termination"], reduced_projected_gradient=vfit["projected_gradient"],
                joint_evaluations=direct["evaluations"], reduced_evaluations=variable["evaluations"],
                grid_sensitive=vfit["grid_sensitive"] or dfit["grid_sensitive"],
            ))
        progress(f"N=2 joint check: {target_name}, beta={beta}")
    return dict(gradient_checks=gradients, n1_discrete_search=searches, n2_joint_checks=joints)
