# Stage 6B.2b — Numerical closure

The targeted HPC report records one unvalidated N=16 beta-1 wide-interval attempt, `extension_paired/random_2707_10/reduced`. Its 2.69×10⁻⁷ adaptive error estimate exceeded the integration tolerance, while the reported adaptive and refined Gauss values differ by 6.83×10⁻¹⁸. The best validated run, `random_2707_13`, is lower by approximately 1.62×10⁻⁵ MSE in the supplied report. These reported values motivate the closure decision. The original HPC JSON and frozen parameters are unavailable locally, so the candidate-specific cause and revised verdict require the HPC replay.

## Independent frozen checks

1. Extract exactly the one historically flagged candidate and the saved incumbent from the targeted JSON. Keep the stored centers, widths and coefficients. Replay the original adaptive call with its original tolerance and subdivision settings. Capture warnings, prioritized panels (`ndin`), final local error estimates, and actual panel contributions. Report repeated breakpoints separately from distinct near-coincident breakpoints. Exact duplicates were already removed by the original sorted-set construction.
2. Integrate each subinterval independently between the original target jumps and every distinct atom center. A separate scalar kernel implementation uses compensated summation. For spans within 64 float64 epsilon of each other on this domain, a float64 quadrature may sample a rounded endpoint. Include a conservative whole-panel contribution bound in the piecewise error estimate. The bound is the span times half the square of the sum of coefficient magnitudes and maximum target magnitude. The high-precision integral retains every such panel.
3. Compute a second independent integral by expanding the squared residual. On each panel the target is constant and every beta-1 atom is an exponential with rate plus or minus log(2)/half-width. Express the residual as a constant plus exponentials around the panel midpoint. Each pair in the square is an exponential with rate equal to the sum of the two slopes. Integrate these terms analytically, with `expm1` for nearly zero summed rates and multiprecision summation at 60 and 100 decimal digits. Record the precision difference and compare local values with the largest reported QUADPACK errors.
4. Replay the fitting and refined Gauss estimates and sweep the split grids with both offsets from 8,192 through 262,144 nominal cells. Require both final resolutions to agree with the analytic result and with each other under the unchanged 10⁻⁷ tolerance. The independent piecewise/adaptive and analytic checks retain the existing 10⁻¹⁰ corroboration criterion. No quadrature or saved flag from the targeted run is modified.

## Why an adaptive estimate can be large

The globally adaptive routine estimates error using nested quadrature rules, with bookkeeping for subdivision priority and error sums. QUADPACK may temporarily inflate a panel's estimate to prioritize subdivision. Its implementation also terminates when the next bisection is too small relative to its floating-point endpoints. If it exits early, broad or inflated panel estimates can remain in the returned aggregate. This explains how the integral can already be accurate even though the algorithm did not meet its own error criterion. Exact duplicate centers alone do not demonstrate this mechanism. [SciPy quad documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.quad.html) · [SciPy QUADPACK implementation](https://raw.githubusercontent.com/scipy/scipy/v1.15.3/scipy/integrate/__quadpack.c)

Locally, a frozen 16-atom synthetic interval fixture with a center two representable steps from a target jump reproduced the warning. QUADPACK prioritized the interval beside the jump and reported an error estimate of 1.40×10⁻⁶. Its MSE agreed with the separately integrated panels to 4.30×10⁻¹⁴, and the piecewise estimate including the tiny-panel bound was 1.66×10⁻¹⁵. The frozen HPC replay prints the corresponding evidence rather than attributing the warning to near coincidence from the reported minimum spacing alone.

All 34 unit tests passed locally. A registry component smoke test against saved local eight-cycle texture artifacts replayed 12 incumbents and 27 fixed references. All passed numerical, monotonicity, fixed-reference, and saved-trial checks.

## Gates and outputs

The registry audit replays all 102 incumbents and their fixed references. It verifies the source recovery hash, nested-budget monotonicity, the saved validated restart comparisons, and the six N=16 embedding/reference checks. A corroborated flagged fit can be excluded from selection when its MSE exceeds the independently validated incumbent by more than twice the unchanged tolerance. Each gets a full 10⁻⁷ error allowance before exclusion. The two allowed bands are empirical numerical safeguards. They are not bounds on the minimum over all possible parameters.

The report retains a separate candidate verdict and registry verdict. If corroborating methods support exclusion but the piecewise adaptive checks do not independently validate the candidate, the incumbent can remain usable and the strict overall gate still fails. The unresolved search flag and the original optimization classifications stay visible. Even a numerical pass applies only to saved fits. No optimization, new starts or ranking analysis is performed.

## HPC execution

Use the Experiment 6 CPU environment with NumPy, SciPy and mpmath. The output directory must be new.

```bash
cd /home/rizk_lab/shared/kiran/kernel-specialization-3d-splatting
git switch experiment5-controlled-kernels
git pull --ff-only origin experiment5-controlled-kernels
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

python -m unittest discover -s experiments/tpami_kernel_approximation/tests -p 'test_*.py'
python -m experiments.tpami_kernel_approximation.close_stage6b2b \
  --input results/experiment6/stage6b2b-20261203-130038/targeted/stage6b2b_summary.json \
  --recovery results/experiment6/stage6b2a-20261203-125011/stage6b2a_recovery.json \
  --output "results/experiment6/stage6b2b-closure-$(date +%Y%m%d-%H%M%S)"
```

Inspect `stage6b2b_closure.json`, `frozen_investigation.csv`, `local_panels.csv`, `registry_closure.csv`, and `fixed_reference_closure.csv`. The terminal summary reports adaptive estimates, warnings, the selected-incumbent comparison, and the revised gate. An unresolved gate exits nonzero after writing the report.
