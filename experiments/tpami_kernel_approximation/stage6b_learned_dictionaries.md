# Stage 6B — Learned 1D dictionaries

The fitting rule described here is historical. See the [Stage 6B.1 quadrature audit and corrected reproduction commands](stage6b1_quadrature.md) before using the pilot results.

## Protocol

Use the same Stage 6A development fields on [−1, 1]. The fitted signal is an intercept plus N full-support unit-peak atoms. Each atom has one signed weight, one center, and one log half-width. This gives 3N+1 parameters across all three betas. Centers are constrained to [−1, 1], widths to [1/64, 1], and all linear coefficients to [−2, 2] for primary fits. The same four geometry starts are paired across beta. Include every admissible Stage 6A lattice and fill the remaining slots with shared random starts (seed 607, indexed by N). Centers of the random starts are sorted initially, and assignments may move freely while fitting. All optimization and quadrature use float64.

The width audit passes one of three Stage 6A lattices at N=1, two at N=2, and all three at N≥4. Wider dictionaries remain in the historical comparison CSV with an ineligible flag. The admissible lattices are re-fit under the common coefficient cap. Their errors are the appropriate like-for-like feasible references. The original Stage 6A unbounded errors remain visible separately. At each valid starts bank, the incumbent is initialized from the feasible fits. Every accepted or rejected trial evaluation with a lower training objective may update it. A separate refined-quadrature check verifies the selected incumbent against each admissible fixed fit.

### Optimization and numerical verification

- For fixed geometry, rank-checked SVD supplies the unbounded diagnostic. When its solution is outside the cap, BVLS solves the bounded linear problem with a trust-region reflective retry. The solver checks coefficient feasibility and the projected KKT residual before using the envelope gradient. An invalid inner solve stops that restart and preserves any valid incumbent. The reduced objective uses L-BFGS-B, with a hard limit of 120 objective/gradient evaluations including the initial solve. Termination codes, projected gradients, rank, singular values, histories, and wall time are retained. Target breakpoints, region endpoints, centers and width-scaled shoulders split the quadrature. The rule integrates both sides of the beta-1 cusp and uses a symmetric zero subgradient at the singular point. The envelope gradient integrates the fixed-coordinate derivative of the continuous objective. It does not differentiate the quadrature grid. Central-difference checks validate the approximation away from active-set transitions, including fixtures with stable active coefficient bounds.
- The selected fit is independently evaluated on a 64-point-per-segment shifted Gauss rule. Two fine-grid resolutions and two paired interior offsets provide independent quadrature checks. Grid-sensitive cases exceed an absolute MSE discrepancy of 10⁻⁷. Optimization-limited cases include nonconverged incumbents, projected gradient above 10⁻⁵, or an increased-budget gain above 10⁻⁵ on the diagnostic subset. The three diagnostic cases are sharp step N=2, thin interval N=4, and eight-cycle texture N=8. The increased-budget run doubles the evaluation cap and adds two shared starts (seed 608). A cap-4 run tests coefficient sensitivity on those cases. Report its raw achieved gain and the gain after considering the cap-2 incumbent, which remains feasible at cap 4.
- For N=1, the independent search evaluates coefficients on a 61×33 center/log-width grid including bounds and refines three separated sampled minima on local 13×13 grids. The grid tests the quadratic and sharp step. It gives an optimum over the sampled points only. For N=2 the joint-parameter SLSQP diagnostic on the sharp step and eight-cycle texture uses the four shared starts and records raw joint loss plus the result after re-solving the linear subproblem at the joint incumbent. Its 240-evaluation budget and extra coefficient solve are diagnostic; use the budget-matched variable-projection runs as the primary result.
- For a rigorous lower-bound follow-up, consider a geometry box around a representative point. For one column, the supremum of the absolute center derivative is bounded by (log 2)·β/h_min times the maximum of r^(β−1) exp[−(log 2)r^β] over r≥0. The absolute log-width derivative is bounded by β/e. Beta 1 admits the same Lipschitz argument across its cusp. Multiply these bounds by the box half-sides and sum over atoms times the coefficient cap. This bounds the change of the fitted function in the uniform L2 norm. Subtract it from a certified lower bound on the fixed-geometry residual norm and take a positive part before squaring. That gives a geometry-box lower bound. Validated quadrature or a dual bound for the constrained linear subproblem would be needed. This conservative bound may require substantial subdivision even at N=2. No continuous-domain certificate was computed.

### Experimental outputs

The pilot covers the eight prioritized fields and N=1, 2, 4, 8. The five Stage 6A contrasts are carried forward with a strict 10⁻⁴ absolute MSE margin on both gaps. Lower MSE favors the left beta when left-minus-right is negative. Each learned comparison applies once per target pair and budget. When listed alongside each of the historical width ratios, those repeated learned gaps are the same measurements. N=16 remains visible as historical data outside this pilot. Optimization-limited or grid-sensitive results are labeled independently of the descriptive raw reversal. Do not use repeated fits or geometries as statistical replicates.

Exports include all restarts, best feasible fits, learned pairwise gaps (including cap-4 diagnostics), capped fixed references, Stage 6A comparisons, practical reversals, and CSV/JSON diagnostics. Inactivity means absolute atom weight ≤10⁻⁶. Width/spacing uses the nearest active atom, feature width uses the interval's full width or the smooth step's transition width, and wavelength uses the analytic texture frequency. Undefined per-atom ratios are blank or null. Inspect width/feature ratios and bound hits before ascribing any reduction in the fixed-dictionary differences to changes of spatial scale.

## Local review checkpoint

The verification and timing subset ran on a Windows CPU with Python 3.10.20, NumPy 2.2.6, and SciPy 1.15.3. The verification took 2.9 s. All 36 derivative checks passed, including 12 with an active coefficient bound. Maximum absolute gradient discrepancy was 8.02×10⁻¹¹. Each of the six N=1 optimized fits beat the best corresponding discrete candidate. The largest same-start polished joint-versus-reduced gap at N=2 was 0.00466. After selecting the best of four starts, the polished joint diagnostic improved on the reduced solution by 0.000290 for beta 1 on the eight-cycle texture. That result shows optimization variability at small N.

The representative timing subset took 7.8 s including doubled-budget and cap-4 diagnostics. It completed 150 restarts, with zero invalid inner evaluations and zero feasible-reference violations. Six of 15 primary fits were optimization-limited. The thin interval at N=4 improved by 0.000212–0.000514 across beta under the expanded restart/evaluation budget. The sole complete target contrast in the timing subset, quadratic versus sharp step at N=2, reproduces five historical Stage 6A reversals over the three lattice ratios. None clears the practical margin in the learned comparison. In the beta-2 minus beta-4 comparison the sign changes, but the quadratic gap is only −1.14×10⁻⁵, versus +2.94×10⁻³ for the step. The subset reproduces the baseline count of 42 reversals across 225 historical Stage 6A contrasts. These developmental checks do not establish kernel dominance or a population-level conclusion.

Extrapolation by N from the local timing subset puts the complete pilot at roughly 20 s on the same host. Higher-budget target-specific solve difficulty and BLAS settings affect runtime. The complete pilot has 384 primary restarts and 90 diagnostic restarts. Execution stopped at the review checkpoint.

## Run locally or on HPC

Use a CPU environment with NumPy and SciPy, plus mpmath for the combined Stage 6A/6B tests. Provide a completed Stage 6A summary file. To regenerate that file locally, use the [Stage 6A commands](README.md). From the root of the repository on Linux:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s experiments/tpami_kernel_approximation/tests -p 'test_*.py'
STAGE6A=results/experiment6/stage6a-verified/stage6a_summary.json
STAMP=$(date +%Y%m%d-%H%M%S)
python -m experiments.tpami_kernel_approximation.run_stage6b \
  --mode verify --output "results/experiment6/stage6b-verify-$STAMP"
python -m experiments.tpami_kernel_approximation.run_stage6b \
  --mode timing --stage6a "$STAGE6A" --output "results/experiment6/stage6b-timing-$STAMP"
```

Use the existing Stage 6A path on HPC. In PowerShell set the two thread variables via `$env:OPENBLAS_NUM_THREADS='1'` and `$env:OMP_NUM_THREADS='1'`; use `Get-Date -Format yyyyMMdd-HHmmss` in place of the date command.

After reviewing the timing and diagnostics, the complete bounded development command is:

```bash
python -m experiments.tpami_kernel_approximation.run_stage6b \
  --mode pilot --stage6a "$STAGE6A" --output "results/experiment6/stage6b-pilot-$STAMP"
```

All modes require a new output directory. They write the full CSV tables, `stage6b_summary.json`, and `timing_and_convergence.md`.
