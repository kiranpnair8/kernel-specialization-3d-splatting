"""Replay the four HPC fits without changing any saved parameter."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.integrate import quad

from .learned import GRID_TOL, MIN_WIDTH, basis, breaks, fit_geometry, fitting_quadrature, pack
from .numerics import BETAS, gauss, midpoint_grid, split_points
from .targets import development_targets


@dataclass(frozen=True)
class FrozenFit:
    beta: int
    centers: tuple
    widths: tuple
    coefficients: tuple
    reported_training_mse: float

    @property
    def name(self):
        return f"n{len(self.centers)}_beta{self.beta}"


FROZEN = (
    FrozenFit(2, (0.434070118903972,), (0.016189724405437898,),
              (0.5057870386954136, -0.33580311484019393), 0.0391533880763),
    FrozenFit(4, (0.4316865888972322,), (0.016200408098204628,),
              (0.505087786077707, -0.31614634793973223), 0.0392762176238),
    FrozenFit(1, (-0.32335043368503696,), (0.015625000000000007,),
              (0.5061064626138209, -0.27089135001374465), 0.0438122420934),
    FrozenFit(1, (-0.18851030889040335, -0.13871152321475796),
              (0.015625000000000007, 0.015625000000000007),
              (0.49999999999031636, -0.38514061382541376, 0.38514061425499574), 0.0428347974811),
)


def target_for_replay():
    return next(t for t in development_targets() if t.name == "texture/cycles_16")


def historical_quadrature(target, point):
    return gauss(breaks(target, point), 32)


def replay(target, frozen):
    point = pack(frozen.centers, frozen.widths)
    coef = np.asarray(frozen.coefficients)
    edges = breaks(target, point)
    shifted = split_points(np.r_[edges, edges[:-1] + .37 * np.diff(edges)])

    def squared_residual(x):
        # Evaluate the saved model as-is. No coefficient solve in the replay.
        x = np.asarray([x])
        return float((basis(x, point, frozen.beta) @ coef - target.evaluate(x))[0] ** 2)

    adaptive, adaptive_error = quad(squared_residual, -1, 1, points=sorted(frozen.centers),
                                    epsabs=1e-12, epsrel=1e-12, limit=300)
    adaptive /= 2
    # The cosine and its squared oscillatory component span integer periods.
    exact_base = (coef[0] - .5)**2 + .3**2 / 2
    rows = []

    def record(rule, resolution, nodes, weights):
        mat = basis(nodes, point, frozen.beta)
        intercept_residual = coef[0] - target.evaluate(nodes)
        contribution = mat[:, 1:] @ coef[1:]
        w = weights / 2
        residual = intercept_residual + contribution
        loss = float(w @ residual**2)
        base = float(w @ intercept_residual**2)
        rows.append(dict(
            fixture=frozen.name, rule=rule, resolution=resolution, nodes=len(nodes),
            weight_sum=float(w.sum()), mse=loss, adaptive_mse=adaptive,
            signed_error=loss-adaptive, intercept_only_mse=base,
            exact_intercept_only_mse=float(exact_base), intercept_only_error=float(base-exact_base),
            kernel_terms_mse_error=float(loss-adaptive-(base-exact_base)),
            coefficient_normal_residual=float(np.linalg.norm(mat.T @ (w * residual), np.inf)),
        ))

    for order in (16, 24, 32, 40, 48, 64, 96):
        record("historical_panels", order, *gauss(edges, order))
        record("shifted_panels", order, *gauss(shifted, order))
    for cells, shift in ((8192, .25), (16384, .25), (16384, .125)):
        record(f"midpoint_offset_{shift:g}", cells, *midpoint_grid(edges, cells, shift))
    record("corrected_fitting", None, *fitting_quadrature(target, point))
    historical = next(r for r in rows if r["rule"] == "historical_panels" and r["resolution"] == 32)
    corrected = rows[-1]
    report = dict(
        fixture=frozen.name, centers=list(frozen.centers), half_widths=list(frozen.widths),
        coefficients=list(frozen.coefficients), adaptive_mse=adaptive, adaptive_error_estimate=adaptive_error/2,
        historical_widest_panel=float(np.max(np.diff(edges))), historical_panels=len(edges)-1,
        historical_mse=historical["mse"], historical_error=historical["signed_error"],
        historical_intercept_only_error=historical["intercept_only_error"],
        historical_kernel_terms_error=historical["kernel_terms_mse_error"],
        corrected_mse=corrected["mse"], corrected_error=corrected["signed_error"],
        pass_reproduced=abs(historical["mse"]-frozen.reported_training_mse) < 5e-13
        and abs(historical["signed_error"]) > GRID_TOL,
        pass_isolated=abs(historical["kernel_terms_mse_error"]) < 1e-11,
        pass_corrected=abs(corrected["signed_error"]) < GRID_TOL/10,
    )
    return rows, report


def benchmark(target, repeats):
    """Time a separate geometry bank, leaving the frozen fixtures untouched."""
    results = []
    for count in (1, 2, 8):
        centers = -.75 + 1.5 * (np.arange(count) + .5) / count + .021
        point = pack(centers, np.linspace(MIN_WIDTH, 2*MIN_WIDTH, count))
        for name, rule in (("historical", historical_quadrature), ("corrected", fitting_quadrature)):
            for beta in BETAS:
                fit_geometry(target, point, beta, quadrature=rule)
            timings = []
            for _ in range(repeats):
                start = perf_counter()
                for beta in BETAS:
                    fit_geometry(target, point, beta, quadrature=rule)
                timings.append((perf_counter() - start) / len(BETAS))
            results.append(dict(rule=name, n_primitives=count, calls_per_repeat=len(BETAS),
                                repeats=repeats, median_ms_per_call=median(timings)*1000))
    return results


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--benchmark-repeats", type=int, default=100,
                        help="Set to zero to run only the immutable frozen-fit replay")
    args = parser.parse_args()
    if args.benchmark_repeats < 0:
        parser.error("--benchmark-repeats must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=False)
    target = target_for_replay()
    sweeps, reports = zip(*(replay(target, f) for f in FROZEN))
    timings = benchmark(target, args.benchmark_repeats) if args.benchmark_repeats else []
    write_csv(args.output/"quadrature_sweep.csv", [r for sweep in sweeps for r in sweep])
    write_csv(args.output/"frozen_replay.csv", reports)
    passed = all(r["pass_reproduced"] and r["pass_isolated"] and r["pass_corrected"] for r in reports)
    report = dict(passed=passed, frozen_fits=reports, objective_timing=timings)
    (args.output/"frozen_replay.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
