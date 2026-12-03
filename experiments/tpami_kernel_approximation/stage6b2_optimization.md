# Stage 6B.2 — Optimization reliability

For recovery of the two grid-sensitive configurations from the expanded HPC pilot, see [Stage 6B.2a](stage6b2a_recovery.md).

## Audit of corrected Stage 6B.1

The audit reads the corrected pilot and independent solver verification as separate inputs. The following counts are from the local Stage 6B.1 reproduction. The supplied HPC summary had 30 of 96 limited primary fits, versus 31 of 96 locally. Run the audit on HPC with its corresponding two JSON files for the per-row HPC verdicts.

| Protocol | Restarts | Budget exhausted | Reported convergence | Large projected gradient | Reported convergence with large gradient | Historically limited best fits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary | 384 | 128 | 256 | 122 | 7 | 31/96 |
| Extended budget and restart bank | 54 | 23 | 31 | 20 | 0 | 3/9 |
| Cap-4 sensitivity | 36 | 21 | 15 | 20 | 0 | 5/9 |

The local audit found zero grid-sensitive restarts and zero invalid inner evaluations in these protocols. Among primary best fits, 20 hit a width bound, 10 hit a center bound, and 27 hit a coefficient bound. These counts overlap. Bound activity alone is compatible with stationarity. The projected gradient uses the feasible directions, and solver termination can reflect progress in the objective without establishing stationarity.

The N=2 signed comparison is polished joint/SLSQP MSE minus variable-projection MSE. Of 24 same-start comparisons, five favored variable projection and four favored joint optimization beyond the grid tolerance. Fifteen were within the grid tolerance. The largest absolute gap was **+0.00465770705**, so variable projection won on the sharp step at β=4 from `random_607_2`. The largest joint advantage at an individual start was **−0.00349018032** on the eight-cycle texture at β=1 from `lattice_1`. Comparing the best of four starts per solver, joint improved that texture and beta by **0.000289718**. The other five target/beta comparisons agreed to grid tolerance. These are paired starts with historical solver-specific budgets, rather than overall evidence that one solver is superior.

## Nested protocol

- At each N=1, 2, 4, 8 use 16 paired lattice/random geometry starts (seed 607), capped at 1,000 objective evaluations per start. N>1 receives an additional warm start from the previous budget's grid-validated best. Keep the old intercept, weights, centers and widths, adding zero-weight atoms. Place them sequentially at the midpoint of the largest gap between existing centers or domain endpoints, using half the gap as the initial half-width clipped to the existing bounds. A left-to-right tie rule is common to every beta. The geometry can differ across beta because previous fits differ.
- Compare embedded and smaller-budget predictions on the same corrected fitting nodes and an independent dense probe. Check prediction and shared-grid MSE equality to 10⁻¹². Check independent refined MSE agreement and non-increasing best-feasible MSE to the existing 10⁻⁷ grid tolerance. Keep the raw embedding, its refitted warm restart, the primary bank and compatible cap-2 historical fits as separate candidates. Supplied coefficients can be feasible before the linear KKT conditions hold. They enter the feasible candidate pool and are never used as reduced-objective gradients before refitting.
- At the five specified settings, separate additional-start sensitivity (8 starts, seed 1607, primary budget) from increased-budget sensitivity (same original starts, 2,000 evaluations). These settings are sharp step N=2, eight-cycle texture N=2 and N=8, thin interval N=4, and sixteen-cycle texture N=4. At all except eight-cycle N=8, compare SLSQP joint and bounded derivative-free Powell with variable projection on the same two designated starts and the same extended budget. Joint polishing is separately counted in coefficient solver calls. Preserve both the signed comparisons and each feasible incumbent.
- At N=1 run a 61×33 center/log-width grid for all eight targets and all betas, then refine three separated sampled minima on 13×13 grids. Run variable-projection and Powell refinement from the best discrete candidate. A full pilot consumes this saved search report as extra feasible N=1 candidates before nesting into N=2. Discrete search supplies a feasible bound, and agreement across solvers supplies empirical evidence only. No continuous global minimum is certified.
- Read the explicit Stage 6A summary. Compare with admissible cap-2 re-fits first, and retain Stage 6A unbounded errors and inadmissible lattice entries separately. Historical candidate replays, per-restart best curves, integration envelopes, stationarity and active constraints remain available. A nonstationary solver success or a missing diagnostic remains distinguishable from an in-budget failure. Observed improvements at or above 10⁻⁴ flag practical optimization uncertainty. Improvements from 10⁻⁵ to 10⁻⁴ flag empirical uncertainty. Small observed gains on checked diagnostics do not certify an optimality gap.

The fitting quadrature, evaluation grids and both scientific margins are inherited from Stage 6B.1. Every retained incumbent is independently scored. Grid-sensitive candidates remain in diagnostic exports. Selection for nesting requires grid validation. The program produces no ranking or reversal analysis.

## Local review checkpoint

All 22 unit tests and the separate 48-comparison derivative verification passed. The expanded N=1 search passed numerical checks for 24 target/beta settings in 13.2 s. The largest difference between its two refinement methods was 1.35×10⁻⁵ MSE. A short second timing run explicitly exercised importing those saved search models and carrying them into the next budget.

The default timing subset covered 27 target/beta/budget settings (sharp step through N=2, thin interval through N=4, and eight-cycle texture through N=8). It took **65.7 s** locally for 774 optimizer runs, 128,605 objective evaluations, and 194,498 coefficient-solver calls. Bound-constrained retries are included in the last count. All 18 embeddings passed, with a largest prediction drift of 3.89×10⁻¹⁶. Every sequence was non-increasing, and all same-cap fixed references were respected. There were zero grid-sensitive restarts. Maximum selected grid envelope was 7.25×10⁻⁸. A candidate with cancellation fraction 0.958 had an envelope of 5.79×10⁻¹⁰.

The extra restart bank improved eight-cycle texture at N=2 for β=4 by 0.001854 MSE over the primary bank. The largest nested-initialization gain in this subset was 8.76×10⁻⁵. Doubling evaluations on the original bank produced no additional improvement on the checked cases. Same-start solver gaps remained visible, including both signs. Across the 27 settings, one was flagged for practical optimization uncertainty, three for empirical uncertainty, one for stationarity, nine lacked follow-up diagnostics, and thirteen were empirically stable on the checks applied. These are optimization diagnostics, independent of any comparative claim about kernels.

The extrapolation is **about 229 s for the full nested pilot**, plus the 13 s N=1 search on the measured local CPU. Use this as a rough planning estimate. The complete nested pilot was held for review.

## Reproduce on HPC

Use the existing CPU environment from the repository root. Set the three source paths to the saved Stage 6A and corrected Stage 6B.1 artifacts. Each output is a new directory.

```bash
cd /home/rizk_lab/shared/kiran/kernel-specialization-3d-splatting
git switch experiment5-controlled-kernels
git pull --ff-only origin experiment5-controlled-kernels
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

STAGE6A=/path/to/stage6a_summary.json
CORRECTED=/path/to/stage6b1-pilot/stage6b_summary.json
VERIFICATION=/path/to/stage6b1-verify/stage6b_summary.json
STAMP=$(date +%Y%m%d-%H%M%S)
BASE="results/experiment6/stage6b2-$STAMP"

python -m unittest discover -s experiments/tpami_kernel_approximation/tests -p 'test_*.py'
python -m experiments.tpami_kernel_approximation.run_stage6b2 --mode audit \
  --stage6a "$STAGE6A" --historical "$CORRECTED" --verification "$VERIFICATION" --output "$BASE/audit"
python -m experiments.tpami_kernel_approximation.run_stage6b2 --mode search \
  --stage6a "$STAGE6A" --historical "$CORRECTED" --verification "$VERIFICATION" --output "$BASE/search"
python -m experiments.tpami_kernel_approximation.run_stage6b2 --mode timing \
  --stage6a "$STAGE6A" --historical "$CORRECTED" --verification "$VERIFICATION" --output "$BASE/timing"
```

After reviewing the timing and optimization results, the full numerical pilot would run with:

```bash
python -m experiments.tpami_kernel_approximation.run_stage6b2 --mode pilot \
  --stage6a "$STAGE6A" --historical "$CORRECTED" --verification "$VERIFICATION" \
  --search "$BASE/search/stage6b2_summary.json" --output "$BASE/pilot"
```

The full design contains 1,536 paired starts, 72 additional nested refits, 360 restart/budget diagnostic attempts, and 48 independent attempts, plus the separate N=1 search. Use the measured timing-subset extrapolation in `stage6b2_summary.json` for planning. It is sensitive to target complexity, coefficient solver activity and CPU/BLAS performance. Start review with `historical_protocol_audit.csv`, `historical_signed_joint_gaps.csv`, `best_fits.csv`, `best_objective_curves.csv` and `independent_solver_gaps.csv`.
