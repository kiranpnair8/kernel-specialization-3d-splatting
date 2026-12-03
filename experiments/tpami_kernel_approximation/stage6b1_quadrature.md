# Stage 6B.1 — Fitting quadrature failure

The optimization follow-up is documented in [Stage 6B.2](stage6b2_optimization.md).

The original HPC run remains the historical failed run. This audit replays its four reported failures from immutable parameters and evaluates the corrected implementation in a new directory.

## Source audit

At commit `6db86f9`, the fitting rule used 32 Gauss–Legendre nodes per panel. Panel boundaries came from the domain, target breakpoints, reporting-region endpoints, atom centers, and centers offset by ±1, ±4 and ±12 half-widths where in the domain. The target `texture/cycles_16` had no breakpoints and its reporting region was the full domain. The number and placement of panels therefore depended on atom geometry and indirectly on the primitive budget. Narrow atoms at low N could cluster most of the nodes in a small part of the domain, leaving one long panel outside the atoms. There was no whole-domain panel spacing constraint. The training rule evaluated the analytic target at its own nodes. The independent rule split each panel further, used 64 nodes per panel, and also evaluated separate refined and shifted midpoint rules.

Gauss weights are physical integration weights, and both fitting and evaluation divide by the domain length of two. The inner weighted least-squares system scales rows by the square root of normalized weights. The fitting objective, gradient and returned coefficient vector came from the same call. The optimizer saves a copy of the geometry with that evaluation's coefficients and objective. The only explicit evaluation reuse returns the initial value and gradient for the optimizer's first call at that initial geometry. The selected restart is the best retained training objective and the independent evaluator uses those exact selected parameters. The frozen replay reproduces the training MSE without any optimizer or coefficient solve. The maximum coefficient normal-equation residual for the historical rule across these examples was below 3×10⁻¹⁶, as expected for inactive coefficient bounds and a well-solved discrete problem.

## Verified mechanism

For the original target `y(x) = 0.5 + 0.3 cos(16πx + 0.37)`, the signal period is 1/8 and its square contains a harmonic with period 1/16. Decompose the residual square with intercept `b` and atom sum `g` into `(b-y)² + 2(b-y)g + g²`. The exact domain mean of the first term is `(b-0.5)² + 0.045`, since the mean cosine is zero and its mean square is 1/2. This term should be independent of atom geometry at fixed intercept. On the old moving panels its quadrature error explained the entire observed error in all four cases. The difference between the full quadrature error and the intercept-only error was at most 2.78×10⁻¹⁷. The large discrepancies came from oscillatory target power away from the narrow atoms. The narrow widths mattered by clustering panel boundaries, while the highest-frequency target had the greatest integration demands. More broadly distributed atoms would generally add useful panel boundaries, but this property was incidental and offered no resolution guarantee.

| Frozen fit | Old longest panel | Historical training MSE | Adaptive MSE | Historical signed error | Corrected signed error |
| --- | ---: | ---: | ---: | ---: | ---: |
| N=1, β=2 | 1.239793 | 0.03915338807632 | 0.04365936523531 | −4.50598e−3 | −6.94e−18 |
| N=1, β=4 | 1.237282 | 0.03927621762384 | 0.04367331630714 | −4.39710e−3 | −6.87e−16 |
| N=1, β=1 | 1.135850 | 0.04381224209343 | 0.04421019493502 | −3.97953e−4 | 0 |
| N=2, β=1 | 0.951212 | 0.04283479748112 | 0.04283441144681 | +3.86034e−7 | +6.94e−18 |

The longest historical panel spanned about 20 periods of the squared-target harmonic. Sweeping orders from 16 through 96, shifting panel subdivision, and comparing with independent adaptive integration reproduce the resolution dependence. For example, for N=1 β=2, the historical error was −4.51×10⁻³ at order 32, −4.53×10⁻⁷ at order 40, and −2.91×10⁻¹³ at order 48. Order 32 with extra shifted splits gave +7.21×10⁻¹². The order dependence was nonmonotonic at coarse orders. Adaptive error estimates were at most 1.41×10⁻¹³.

## Correction and numerical validation

Both reduced and joint fitting now start from a fixed 64-panel mesh with spacing 1/32. That spacing is half of the shortest target-power period and twice the minimum allowed half-width. Breakpoints, reporting-region endpoints, and atom centers refine that mesh for every β. Using 20 Gauss nodes per panel gives 1,280 background nodes, never leaves a panel wider than 1/32, and prevents a panel from crossing a β=1 center cusp. The background mesh is common to every fit. For identical geometry all three β use the same center splits. The continuous envelope gradient still integrates the fixed-coordinate derivative. The β=1 center has a symmetric zero subgradient, and the quadrature nodes are interior to the split panels. Validation includes moving narrow atoms across a background-mesh knot, the original active-bound fixtures, and the independent N=1 and N=2 checks.

- All 18 unit tests passed. All 48 derivative comparisons passed, including 12 with active coefficient bounds, with maximum absolute error 3.13×10⁻¹⁰. There were no active-set transitions in the derivative fixtures.
- The numeric-only local pilot took 20.5 s for 474 restarts and 96 primary fits. There were zero grid-sensitive primary fits, zero feasible-reference failures, and zero invalid inner evaluations. The largest training-to-refined MSE difference among primary fits was 1.77×10⁻¹⁶ and among 16-cycle primary fits was 1.39×10⁻¹⁷. The maximum full grid envelope across primary and diagnostic best fits was 7.25×10⁻⁸, below the existing 10⁻⁷ threshold. Optimization remains a separate concern: 31 primary fits were flagged as optimization-limited.
- Timed objective calls on a separate narrow-geometry bank, including the coefficient solve and gradient, took a median 0.095 → 0.129 ms at N=1, 0.119 → 0.171 ms at N=2, and 0.382 → 0.339 ms at N=8 on the local CPU with single-thread BLAS. The frozen replay itself used saved coefficients throughout.

Target definitions, admissible bounds, coefficient caps, evaluation quadrature, restart schedules, and margins are preserved. The numerical-only run omits all ranking and reversal exports.

## Reproduce

Run from the repository root with the Stage 6B CPU dependencies. Use fresh output paths as below.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
STAMP=$(date +%Y%m%d-%H%M%S)
python -m unittest discover -s experiments/tpami_kernel_approximation/tests -p 'test_*.py'
python -m experiments.tpami_kernel_approximation.diagnose_stage6b_quadrature \
  --output "results/experiment6/stage6b1-frozen-$STAMP"
python -m experiments.tpami_kernel_approximation.run_stage6b \
  --mode verify --numerical-only --output "results/experiment6/stage6b1-verify-$STAMP"
python -m experiments.tpami_kernel_approximation.run_stage6b \
  --mode pilot --numerical-only --output "results/experiment6/stage6b1-pilot-$STAMP"
```

Inspect `frozen_replay.csv`, `frozen_replay.json` and `quadrature_sweep.csv` from the replay, then `gradient_checks.csv` from verification and `stage6b_summary.json` from the pilot. Set `--benchmark-repeats 0` for a replay without benchmarking. In PowerShell set the thread variables via `$env:OPENBLAS_NUM_THREADS='1'` and `$env:OMP_NUM_THREADS='1'` and replace the date command with `$STAMP = Get-Date -Format yyyyMMdd-HHmmss`.
