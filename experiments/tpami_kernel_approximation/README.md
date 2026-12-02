# Experiment 6A — Analytical verification and fixed 1D dictionaries

Stage 6B has a separate [learned-dictionary runbook and review checkpoint](stage6b_learned_dictionaries.md).

See the [review protocol](../../docs/experiment6_intrinsic_spatial_kernel_approximation.md) for the larger experimental design. This stage is CPU-only and uses a frozen development bank. It makes no statistical claim about a population of targets.

## Run from the repository root

Use Python 3.10 or newer with NumPy, SciPy, mpmath, and Matplotlib. The local validation used Python 3.10, NumPy 2.2.6, SciPy 1.15.3, Matplotlib 3.10.9, and mpmath 1.3.0. Ordinary NumPy/SciPy CPU builds suffice.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s experiments/tpami_kernel_approximation/tests -p 'test_*.py'
RUN_DIR="results/experiment6/stage6a-$(date +%Y%m%d-%H%M%S)"
python -m experiments.tpami_kernel_approximation.run_stage6a --output "$RUN_DIR"
```

The runner requires a fresh output directory. It writes CSV tables, a combined `stage6a_summary.json`, the `numerical_validation.md` report, and vector PDF plus PNG plots. A failed validation is persisted and returns a nonzero exit status. Results stay under the gitignored `results/` directory.

## Analytical and normalization checks

The lemma fixes a centered atom, unit scale and no intercept. Symmetry reduces the uniform projection to a one-sided integral. Float64 Gauss–Legendre integration constructs the residual from the small profile deviation computed by `expm1`. It evaluates the projection coefficient difference algebraically before squaring residuals, preserving errors smaller than roundoff in the two moments of the direct subtraction. Independent mpmath integrals at 80 and 100 decimal digits evaluate the direct projection formula. The raw float64 subtraction is retained as a negative control. The predeclared fitted slope uses the five smallest domain-to-scale ratios. For the constant with a free intercept, the intercept-only representation has exactly zero residual. The cusp comparison checks whether beta 1 wins, since the lemma gives the same leading error order for beta 2 and 4.

The full-support unit-peak profile in the pilot is exp(−log(2)·|x/h|^β). The normalization audit checks the whole-line mass and normalized central second moment by independent improper integration. Half-maximum matching sets the physical `h` directly. The second-moment option solves for `h` so the square root of the variance matches the requested width. Second-moment matching is a normalization check in Stage 6A. All pilot dictionary comparisons hold the physical half-maximum width fixed across beta.

## Fixed dictionary and checks

- The domain is [−1, 1]. The N lattice centers are equal-cell midpoints, the spacing is 2/N, and half-width is spacing multiplied by 0.5, 1, or 2. At N=1, the center is 0 and the reference spacing is the full domain length, 2. Budgets are 1, 2, 4, 8, and 16. These dictionaries are regenerated at each budget and are generally non-nested. MSE need not decrease at every budget increment.
- The bank has 12 target conditions defined in `targets.py`. Target parameters are deterministic and shared across beta. There are no statistical replicates in this bank. Reserve independently specified targets for confirmation. Region MSE uses the transition band for step targets, foreground for thin intervals, and the central texture segment for the heterogeneous field. For the other targets it uses the whole domain.
- The solver uses float64 Gauss–Legendre quadrature split at target breakpoints, region endpoints, and centers. It fits an intercept plus N weights with SVD, checks rank and MSE with independent column-pivoted QR on the same weighted system, and refits on shifted, higher-order quadrature. The independent split fine grid uses paired interior offsets on 16,384 nominal cells. The report also checks 8,192 cells and a second offset. Rank cutoff is 10⁻¹² relative to the leading singular value. Solver MSE checks use an absolute 10⁻¹¹ tolerance and the grid checks use 10⁻⁷. These are numerical checks, distinct from a scientific margin.
- The CSV records singular values, condition numbers, coefficient vectors and norms. The cancellation fraction is one minus the integrated absolute prediction divided by the integrated sum of absolute contributions, including the intercept. The bounded check uses `|coefficient| ≤ 2` for the sharp step and eight-cycle texture at N=8 and 16, ratios 1 and 2. It checks the box and first-order KKT conditions, trying trust-region reflective least squares if BVLS fails the check. Termination codes and achieved errors are retained.
- Each pair reports left-beta MSE minus right-beta MSE. A gap is unresolved if a fit fails a check or the absolute gap does not clear the larger of 10⁻¹² and the sum of the two empirical numerical envelopes. These envelopes are measured discrepancies. The rankings preserve raw order and the set of numerically undefeated betas. Constant fits are tied to numerical tolerance. The plot floor of 10⁻³² is display-only.

The output suite comprises `analytical_projection.csv`, `normalization.csv`, `pilot_fits.csv`, `paired_gaps.csv`, `kernel_rankings.csv`, and `bounded_sensitivity.csv`. The latter can be joined by target, budget, width ratio and beta to assess whether the coefficient cap changes rankings. The analytical plot overlays the high-precision projections on the stable float64 curves. The three budget plots keep the width ratios separate.

## Local Stage 6A result

The CPU run took 14.6 s. The fitted orders for beta 1, 2 and 4 were 2.000000, 4.000000 and 8.000000 on the constant and 4.000000, 1.998805 and 2.000000 on the cusp. Beta 4 won for the constant and beta 1 for the cusp at each of the five smallest ratios in the intercept-free lemma. Adding the intercept made the constant exact for all three. The stable residual agreed with the multiprecision projection to within 3.61×10⁻¹² relative error. Direct float64 subtraction produced nine nonpositive errors. The mass and moment formulas agreed with improper quadrature to within 6.67×10⁻¹⁶ relative error.

All 540 fits passed the solver and integration checks, including the smallest half-width of 0.0625. Maximum MSE discrepancies were 1.39×10⁻¹⁵ between solver checks and 2.25×10⁻⁸ across grid checks. Of 540 paired gaps, 54 were unresolved, including 45 constant and nine affine comparisons. The sharp step had eight numerically unique beta-1 wins, one beta-2 win, and six beta-4 wins across its 15 dictionaries. The smooth polynomial had zero, twelve and three respectively. Across the eight predefined target/budget/width settings for the coefficient cap, the lowest-MSE beta stayed the same. Ten of 24 bounded fits had active bounds, and the largest MSE increase was 0.01887. These are descriptive checks on one development bank, with each dictionary using its own spacing and width. A stable empirical rank is not a certified comparison between families with learnable geometry.
