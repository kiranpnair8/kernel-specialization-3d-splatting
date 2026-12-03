"""Numerical-only 2D benchmark for the Stage 6C.1 infrastructure."""

import argparse
from dataclasses import asdict
import math
from pathlib import Path
import platform
from time import perf_counter
import tracemalloc

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.optimize import lsq_linear

from . import spatial2d as model
from .learned import CAP, MIN_WIDTH, projected_norm
from .numerics import BETAS
from .quadrature2d import Grid, INTEGRATION_TOL, PRACTICAL_MARGIN, adaptive_integral, build_grid
from .run_stage6b import write
from .targets2d import SEED_BANKS, Target2D, fixtures

BENCHMARK = (
    ("sharp", 1, [[.95, -.98]], [MIN_WIDTH]),
    ("strip", 2, [[-.11, .21], [-.11, .21]], [.12, .12]),
    ("curved", 4, [[.3, -.23], [.02, .2], [-.09, .19]], [.04, .14, .055]),
    ("texture", 2, [[-.2, .1], [-.1999998, .1], [.32, -.23], [.84, .12]], [.11, .11, .09, MIN_WIDTH]),
)


def scalar_atom(x, y, center, width, beta):
    # Independent from the vectorized squared-radius and derivative code.
    return 2**(-(math.hypot(x-center[0], y-center[1])/width)**beta)


def derivative_checks():
    target = Target2D("polynomial")
    x = np.array([[-.99, .92], [-.21, .18], [.15, -.31], [.61, .34], [.96, -.98]])
    grid = Grid(x, np.array([.12, .19, .31, .25, .13]))
    rows = []
    for beta in BETAS:
        for fixture, centers, widths, coefficients in (
            ("interior", [[-.19, .15], [.59, .38]], [.061, .27], [.3, -.5, .7]),
            ("active_bounds", [[-1., 1.], [1., -1.]], [MIN_WIDTH, 1.], [2., -2., .7]),
        ):
            p = np.r_[coefficients, np.ravel(centers), np.log(widths)]
            _, grad = model.objective(grid, target, centers, widths, beta, coefficients, gradient=True)
            analytic = np.r_[grad["coefficients"], grad["centers"].ravel(), grad["log_widths"]]
            truth = target.evaluate(x)

            def reference(z):
                a, mu, h = z[:3], z[3:7].reshape(2, 2), np.exp(z[7:])
                residual = [a[0]+math.fsum(a[i+1]*scalar_atom(px, py, mu[i], h[i], beta)
                                           for i in range(2))-v for (px, py), v in zip(x, truth)]
                return float(grid.weights @ np.square(residual))

            lower = np.r_[[-2.]*3, [-1.]*4, [np.log(MIN_WIDTH)]*2]
            upper = np.r_[[2.]*3, [1.]*4, [0.]*2]
            directions = list(np.eye(len(p)))
            direction = np.random.default_rng(716).normal(size=len(p))
            directions.append(direction/np.linalg.norm(direction))
            small = 1e-6
            for i, v in enumerate(directions):
                if fixture == "active_bounds":
                    v = np.where(p == lower, np.abs(v), np.where(p == upper, -np.abs(v), v))
                    numeric = (-3*reference(p)+4*reference(p+small*v)-reference(p+2*small*v))/(2*small)
                else:
                    numeric = (reference(p+small*v)-reference(p-small*v))/(2*small)
                expected = float(analytic @ v)
                error = abs(expected-numeric)
                rows.append(dict(beta=beta, fixture=fixture, direction=i, analytical=expected,
                                 independent_numeric=numeric, absolute_error=error,
                                 passed=error <= 3e-8+2e-6*abs(expected)))
    return rows


def kernel_checks():
    target = Target2D("polynomial")
    rows = []
    for beta in BETAS:
        width = .23
        mass, rad2, coordinate2 = model.moments(beta, width)
        radial_weight = lambda r: 2*np.pi*r*scalar_atom(r, 0, (0., 0.), width, beta)
        m, _ = quad(radial_weight, 0, np.inf, epsabs=1e-12)
        s, _ = quad(lambda r: r*r*radial_weight(r), 0, np.inf, epsabs=1e-12)
        center = np.array([[.94, -.92]])
        squared = lambda x, y: scalar_atom(x, y, center[0], width, beta)**2
        independent, adaptive_error = adaptive_integral(target, squared, center, [width])
        g = build_grid(target, center, [width], transpose=True, order=12)
        finite_mse = float(g.weights @ model.basis(g.points, center, [width], beta)[:, 1]**2)
        # For beta=2 the finite-square integral additionally factors exactly.
        closed = None
        if beta == 2:
            scale = math.sqrt(2*math.log(2))/width
            closed = math.prod(math.sqrt(math.pi)/(2*scale) *
                               (math.erf(scale*(1-c))-math.erf(scale*(-1-c))) for c in center[0])/4
        discrepancies = [abs(independent-finite_mse), adaptive_error]
        if closed is not None:
            discrepancies.append(abs(finite_mse-closed))
        infinite_squared_mass = model.moments(beta, width*2**(-1/beta))[0]
        cells = model.basis([[0, 0], [width, 0], [0, width]], [[0, 0]], [width], beta)[:, 1]
        row = dict(beta=beta, infinite_mass=mass, numerical_mass=m, radial_second=rad2,
                   coordinate_second=coordinate2, numerical_radial_second=s/m,
                   mass_absolute_error=abs(m-mass), moment_absolute_error=abs(s/m-rad2),
                   finite_square_atom_squared_mse=finite_mse, adaptive_mse=independent,
                   adaptive_error_estimate=adaptive_error, gaussian_closed_form_mse=closed,
                   finite_fraction_of_squared_mass=4*finite_mse/infinite_squared_mass,
                   peak=float(cells[0]), half_maximum=float(cells[1]),
                   passed=(max(discrepancies) < INTEGRATION_TOL and abs(m-mass) < 1e-10 and
                           abs(s/m-rad2) < 1e-10 and 4*finite_mse < infinite_squared_mass and
                           np.allclose(cells, [1., .5, .5], rtol=0, atol=1e-14)))
        row["passed"] = bool(row["passed"])
        rows.append(row)
    return rows


def assess(target, beta, centers, widths, coefficients, fit_grid, train_mse):
    # Transpose the fine Gauss sweep. Uniform checks use both offsets at
    # both resolutions. All rules respect the analytic target partition.
    reference = build_grid(target, centers, widths, order=12, max_panel=1/24, transpose=True)
    ref = model.objective(reference, target, centers, widths, beta, coefficients)
    peak_grid_bytes = reference.points.nbytes + reference.weights.nbytes
    grid_results = {}
    for count in (128, 256):
        for offset in (.125, .25):
            grid = build_grid(target, centers, widths, cells=count, max_panel=None,
                              offsets=(offset, .5-offset))
            peak_grid_bytes = max(peak_grid_bytes, grid.points.nbytes + grid.weights.nbytes)
            grid_results[f"{count}_{offset:g}"] = model.objective(grid, target, centers, widths, beta, coefficients)
    envelope = max(abs(ref-train_mse), *(abs(x-ref) for x in grid_results.values()),
                   max(grid_results.values())-min(grid_results.values()))
    return dict(fitting_mse=train_mse, independent_gauss_mse=ref, **{f"grid_{k}": v for k, v in grid_results.items()},
                envelope=envelope, evaluation_nodes=len(reference.points), fitting_nodes=len(fit_grid.points),
                peak_evaluation_grid_storage_bytes=peak_grid_bytes,
                integration_passed=envelope <= INTEGRATION_TOL)


def benchmark(target, beta, centers, widths):
    began = perf_counter()
    grid = build_grid(target, centers, widths)
    build_seconds = perf_counter()-began
    start = perf_counter()
    fit = model.fit_linear(grid, target, centers, widths, beta)
    solve_seconds = perf_counter()-start
    start = perf_counter()
    a = model.basis(grid.points, centers, widths, beta)*np.sqrt(grid.weights)[:, None]
    y = target.evaluate(grid.points)*np.sqrt(grid.weights)
    independent = lsq_linear(a, y, bounds=(-CAP, CAP), method="trf", tol=1e-12, max_iter=300)
    check = float(np.linalg.norm(a @ independent.x-y)**2)
    independent_kkt = projected_norm(independent.x, a.T @ (a @ independent.x-y), [(-CAP, CAP)]*a.shape[1])
    independent_seconds = perf_counter()-start
    del a, y
    timings = {}
    tracemalloc.start()
    try:
        model.fit_linear(grid, target, centers, widths, beta)
        timings["solve_traced_peak_bytes"] = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    for name, with_gradient in (("objective", False), ("gradient", True)):
        model.objective(grid, target, centers, widths, beta, fit["coefficients"], with_gradient)
        samples = []
        for _ in range(5):
            start = perf_counter()
            model.objective(grid, target, centers, widths, beta, fit["coefficients"], with_gradient)
            samples.append(perf_counter()-start)
        timings[f"{name}_seconds"] = float(np.median(samples))
        tracemalloc.start()
        try:
            model.objective(grid, target, centers, widths, beta, fit["coefficients"], with_gradient)
            timings[f"{name}_traced_peak_bytes"] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    audit = assess(target, beta, centers, widths, fit["coefficients"], grid, fit["mse"])
    row = dict(
        target=target.family, n_primitives=len(centers), beta=beta, fitting_grid_build_seconds=build_seconds,
        solve_seconds=solve_seconds, independent_solver_seconds=independent_seconds,
        independent_solver_mse=check, independent_solver_gap=check-fit["mse"],
        independent_solver_kkt=independent_kkt,
        geometry=centers, half_widths=widths, **timings, **audit,
        **{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in fit.items()},
    )
    row["passed"] = bool(fit["feasible"] and fit["inner_valid"] and audit["integration_passed"] and
                         abs(check-fit["mse"]) < 1e-9 and independent_kkt <= 1e-9)
    return row


def structure_checks():
    """Exact control integrals and frozen signed cancellation stress."""
    sharp = Target2D("sharp", orientation=.63)
    constant = Target2D("polynomial", background=.43, foreground=.43)
    aligned = Target2D("sharp", translation=(.14, -.07))
    polynomial = Target2D("polynomial")
    # If z is the polynomial before intensity scaling, E[z]=.3
    # and E[z^2]=.10506 from the uniform monomial moments.
    polynomial_mse = .2**2 + 2*.2*.6*.3 + .6**2*.10506
    rows = []
    for t, expected in ((sharp, .5*(.2**2+.8**2)),
                        (aligned, .57*.2**2+.43*.8**2), (constant, .43**2),
                        (polynomial, polynomial_mse)):
        g = build_grid(t)
        naive = build_grid(t, boundary_aware=False)
        observed = g.weights @ t.evaluate(g.points)**2
        unpartitioned = naive.weights @ t.evaluate(naive.points)**2
        adaptive, error = adaptive_integral(t, lambda x, y: float(t.evaluate([[x, y]])[0])**2)
        rows.append(dict(family=t.family, orientation=t.orientation, translation=t.translation,
                         expected_mse=expected, split_mse=float(observed), adaptive_mse=adaptive,
                         adaptive_error_estimate=error, unpartitioned_tensor_mse=float(unpartitioned),
                         unpartitioned_absolute_error=float(abs(unpartitioned-expected)),
                         passed=bool(max(abs(expected-observed), abs(expected-adaptive),
                                         abs(g.weights.sum()-1)) < 1e-12)))
    stress = []
    center = np.array([[.981, -.98], [.9810002, -.98]])
    widths = [MIN_WIDTH]*2
    for beta in BETAS:
        # A sub-pixel perturbation with nearly cancelling signed amplitudes.
        c = [.43, 2., -2.]
        g = build_grid(constant, center, widths)
        mse = model.objective(g, constant, center, widths, beta, c)
        report = assess(constant, beta, center, widths, c, g, mse)
        points = np.array([[.98, -.981], [-.4, .35], [.3, -.11], [1, -1]])
        values = model.predict(points, center, widths, beta, c)
        permutation = np.max(np.abs(values-model.predict(points, center[::-1], widths, beta, [c[0], c[2], c[1]])))
        padded = model.predict(points, np.vstack([center, [.2, .1]]), [*widths, .2], beta, [*c, 0.])
        embedding = np.max(np.abs(values-padded))
        zero = model.objective(g, constant, center, widths, beta, [.43, 0., 0.])
        cancel = model.objective(g, constant, np.repeat(center[:1], 2, axis=0), widths, beta, c)
        fit = model.fit_linear(g, constant, center, widths, beta)
        stress.append(dict(
            beta=beta, half_width=MIN_WIDTH, center_separation=float(np.linalg.norm(center[1]-center[0])),
            intercept_only_mse=zero, exact_duplicate_cancellation_mse=cancel,
            permutation_max_difference=float(permutation), padding_max_difference=float(embedding),
            near_duplicate_fit_rank=fit["rank"], near_duplicate_condition=float(
                fit["singular_values"][0]/fit["singular_values"][-1]),
            constant_fit_mse=fit["mse"], **report,
            passed=bool(report["integration_passed"] and max(zero, cancel, fit["mse"]) < 1e-26 and
                        fit["inner_valid"] and max(permutation, embedding) < 1e-13),
        ))
    return rows, stress


def symmetry_checks():
    x = np.array([[.14, .08], [-.23, .35], [.3, .06]])
    center = np.array([[.1, .15]])
    width = .2
    angle = .83
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    rows = []
    for beta in BETAS:
        values = model.basis(x, center, [width], beta)
        translation = np.array([-.2, .3])
        e_translate = np.max(np.abs(values-model.basis(x+translation, center+translation, [width], beta)))
        e_rotate = np.max(np.abs(values-model.basis(x@rotation.T, center@rotation.T, [width], beta)))
        # A one-sided center derivative of the atom has opposite signs
        # at beta=1. Test the cusp convention separately from smooth FD.
        _, dc, _ = model.basis(center, center, [width], beta, derivative=True)
        base = scalar_atom(*center[0], center[0], width, beta)
        step = 1e-7
        slope = (scalar_atom(*center[0], (center[0, 0]+step, center[0, 1]), width, beta)-base)/step
        left = (base-scalar_atom(*center[0], (center[0, 0]-step, center[0, 1]), width, beta))/step
        expected = -math.log(2)/width if beta == 1 else 0.
        rows.append(dict(beta=beta, translation_error=float(e_translate), rotation_error=float(e_rotate),
                         coincident_center_convention=float(np.max(np.abs(dc))),
                         right_slope=slope, left_slope=left, beta1_nondifferentiable=beta == 1,
                         passed=bool(max(e_translate, e_rotate) < 1e-14 and not dc.any() and
                                     max(abs(expected-slope), abs(-expected-left)) < 2e-6)))
    return rows


def figures(targets, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.linspace(-1, 1, 320)
    points = np.column_stack([a.ravel() for a in np.meshgrid(x, x)])
    fig, axes = plt.subplots(2, 4, figsize=(8.2, 4.3), layout="constrained")
    for t, axis in zip(targets, axes.flat):
        field = axis.imshow(t.evaluate(points).reshape(len(x), len(x)), origin="lower", extent=(-1,1,-1,1),
                            cmap="gray", vmin=0, vmax=1)
        axis.set_title(t.family.capitalize(), fontsize=9)
        axis.set_xticks([])
        axis.set_yticks([])
    axes.flat[-1].axis("off")
    fig.colorbar(field, ax=list(axes.flat), shrink=.8, label="Target intensity")
    for ext in ("png", "pdf"):
        fig.savefig(output/f"development_targets_2d.{ext}", dpi=250)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(7, 2.5), layout="constrained")
    for beta, axis in zip(BETAS, axes):
        field = axis.imshow(model.basis(points, [[0, 0]], [.28], beta)[:, 1].reshape(len(x),len(x)),
                            origin="lower", extent=(-1,1,-1,1), vmin=0, vmax=1)
        axis.contour(x, x, field.get_array(), levels=[.5], colors="white", linewidths=.8)
        axis.set_title(rf"$\beta={beta}$", fontsize=10)
        axis.set_xticks([-1, 0, 1])
        axis.set_yticks([-1, 0, 1])
    fig.colorbar(field, ax=list(axes), shrink=.8, label="Kernel value")
    for ext in ("png", "pdf"):
        fig.savefig(output/f"unit_peak_kernels_2d.{ext}", dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    targets = fixtures()
    bank = {t.family: t for t in targets}
    structural, stress = structure_checks()
    benchmark_rows = []
    for family, beta, centers, widths in BENCHMARK:
        row = benchmark(bank[family], beta, centers, widths)
        benchmark_rows.append(row)
        print(f"{family} N={len(centers)} beta={beta}: grid envelope {row['envelope']:.3g}, "
              f"solver gap {row['independent_solver_gap']:.3g}, passed={row['passed']}", flush=True)
    tables = dict(
        derivative_checks=derivative_checks(), kernel_moments_and_truncation=kernel_checks(),
        symmetry_and_cusps=symmetry_checks(), analytic_target_integrals=structural, cancellation_and_embedding=stress,
        benchmark=benchmark_rows,
    )
    verdict = all(r["passed"] for rows in tables.values() for r in rows)
    summary = dict(
        passed=verdict, elapsed_seconds=perf_counter()-start, python=platform.python_version(),
        numpy=np.__version__, scipy=scipy.__version__, practical_margin=PRACTICAL_MARGIN,
        integration_tolerance=INTEGRATION_TOL, development_seed_bank=list(SEED_BANKS["development"]),
        reserved_confirmatory_seed_bank=list(SEED_BANKS["confirmatory"]),
        benchmark_count=len(benchmark_rows), derivative_count=len(tables["derivative_checks"]),
        max_derivative_absolute_error=max(r["absolute_error"] for r in tables["derivative_checks"]),
        max_benchmark_envelope=max(r["envelope"] for r in benchmark_rows),
        failed_checks={name: sum(not r["passed"] for r in rows) for name, rows in tables.items()},
    )
    tables["target_fixtures"] = [asdict(t) for t in targets]
    write(args.output, tables, summary, stem="stage6c1_validation", write_notes=False)
    figures(targets, args.output)
    print(f"Stage 6C.1: {summary['derivative_count']} derivative comparisons | "
          f"maximum benchmark envelope {summary['max_benchmark_envelope']:.3g} | "
          f"{summary['elapsed_seconds']:.1f}s | {'PASS' if verdict else 'FAIL'}")
    print(f"Report: {args.output/'stage6c1_validation.json'}")
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
