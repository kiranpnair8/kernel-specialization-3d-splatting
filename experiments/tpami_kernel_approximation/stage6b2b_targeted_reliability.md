# Stage 6B.2b — Targeted optimization reliability

The [final numerical closure](stage6b2b_numerical_closure.md) replays the saved flagged N=16 candidate and validates the registry separately.

The supplied HPC recovery passed numerical validation, monotonicity and same-cap feasibility on all 96 settings. It confirmed grid under-resolution in six saved candidates and changed two selections. The recovered N=8 beta-1 MSEs are 0.000114040524459 on the thin interval and 0.000171223973139 on the wide interval. The original failed pilot and the passing recovery remain separate read-only inputs. The program verifies that the recovery SHA-256 identifies the original pilot and checks that every selected input is feasible and numerically validated. For a complete targeted run the two artifacts must cover all 96 settings.

## Search and reporting policy

- **Audit.** Export the original and recovered classifications and stationarity diagnostics for every incumbent. Practical or empirical optimization uncertainty, unresolved stationarity, missing follow-up diagnostics, budget exhaustion with negligible observed gain, and empirical stability remain explicit. Configurations outside the targeted search retain their recovered classification.
- **Priority.** For each beta at eight-cycle texture N=2 and sixteen-cycle texture N=4, run two independent banks of 32 generic starts (seeds 2607 and 2608). Separately run two banks of eight frequency-aware starts (2667 and 2668). The latter choose analytic cosine antinodes without replacement, jitter by up to 0.08 wavelengths, and draw widths from the same distribution across all betas (0.04–0.35 wavelengths, clipped to the physical bounds). This is an initialization policy. Target values, constraints, and coefficient caps are shared. The independent joint/SLSQP and reduced Powell diagnostics start from the same predeclared frequency-bank geometry used by variable projection. Their signed same-start gaps and raw joint objectives are saved.
- **Stationarity.** Add one reduced polishing restart initialized at the recovered incumbent for each beta at each priority setting and each target/budget pair where any beta remains stationarity-unresolved or exceeds the projected-gradient threshold. No random search is added on stationarity-only settings. Export before/after geometry projected gradient, coefficient KKT residual, and integrated MSE separately. A stationary result with higher error does not replace the saved feasible incumbent.
- **N=16 intervals.** For both intervals and all betas retain the recovered N=8 embedding with eight zero-weight atoms, test exact prediction equivalence, and refit from its geometry. Run 16 paired lattice/random starts (seed 2707), plus the one nested refit. Audit all three admissible Stage 6A lattices at coefficient cap 2. Keep the Stage 6A unbounded errors alongside the capped fixed-reference scores. If an updated lower-budget incumbent beats any saved upper-budget incumbent beyond grid tolerance, audit an exact zero-weight embedding into that larger pool without adding optimizer restarts. This extension is motivated by the existing Stage 6A results and remains developmental.

Every production attempt uses at most 2,000 objective evaluations. Preserve the Stage 6B.1 fitting mesh and Stage 6B.2a independent evaluation refinement. Each restart, signed solver gap, and cumulative best MSE is retained. Bank gains are incremental from the incumbent entering that bank. Best bank MSE is also available for comparing independent starts against the same recovered baseline. Keep all recovered candidates unless a grid-validated candidate improves the incumbent. The 10⁻⁷ integration threshold, 10⁻⁵ empirical stability threshold and 10⁻⁴ practical margin are unchanged. Observed material gains remain flagged. A small gain on the predefined search is empirical evidence about that search budget. No global optimality or ranking-reversal conclusion follows from it.

## Local validation and cost checkpoint

All 29 CPU tests passed. The local Stage 6B.2 timing/recovery pair has 27 configurations. The targeted timing run used 30 optimizer attempts and 1,707 objective evaluations in 3.2 s at the 120-evaluation timing cap. It replayed the eight-cycle N=2 bank and a stationarity-only group. Six polishes met the first-order thresholds, with four smaller projected gradients and zero gains at the practical MSE margin.

The main timing run also tested three thin-interval N=16 cases using a local N=4 model padded to N=8 as a timing proxy. All three passed the nesting and capped-reference checks. Proxy outputs are reported separately and are excluded from the validated registry. A second timing-only check used frozen local Stage 6B.1 sixteen-cycle N=4 models for all betas. Its 21 attempts passed grid evaluation and used 1,567 objective evaluations. Neither timing proxy substitutes for the actual recovered HPC incumbents.

The six priority cases require 498 attempts and the six N=16 cases require 102. Their combined evaluation ceiling is 1,200,000, plus up to 6,000 per additional stationarity-only target/budget pair. Extrapolating the observed short-run per-evaluation costs to all of those ceilings gives about 16 minutes locally for priority and extension work, excluding extra stationarity-only work. This is a planning estimate, not a time bound. Coefficient-solver activity and earlier convergence can change it substantially. The full targeted HPC run was not launched from the local checkout.

## HPC commands

Use the Experiment 6 CPU environment with NumPy, SciPy and mpmath. Set `STAGE6A` to the reproduced Stage 6A summary on HPC. Use new output directories.

```bash
cd /home/rizk_lab/shared/kiran/kernel-specialization-3d-splatting
git switch experiment5-controlled-kernels
git pull --ff-only origin experiment5-controlled-kernels
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

STAGE6A=/path/to/stage6a_summary.json
PILOT=results/experiment6/stage6b2-20261203-122013/pilot/stage6b2_summary.json
RECOVERY=results/experiment6/stage6b2a-20261203-125011/stage6b2a_recovery.json
BASE="results/experiment6/stage6b2b-$(date +%Y%m%d-%H%M%S)"

python -m unittest discover -s experiments/tpami_kernel_approximation/tests -p 'test_*.py'
python -m experiments.tpami_kernel_approximation.run_stage6b2b --mode audit \
  --stage6a "$STAGE6A" --pilot "$PILOT" --recovery "$RECOVERY" --output "$BASE/audit"
python -m experiments.tpami_kernel_approximation.run_stage6b2b --mode timing \
  --stage6a "$STAGE6A" --pilot "$PILOT" --recovery "$RECOVERY" --output "$BASE/timing"
python -m experiments.tpami_kernel_approximation.run_stage6b2b --mode targeted \
  --stage6a "$STAGE6A" --pilot "$PILOT" --recovery "$RECOVERY" --output "$BASE/targeted"
```

Inspect `reliability_audit.csv`, `bank_gains.csv`, `restart_curves.csv`, `targeted_restarts.csv`, `stationarity_checks.csv`, `interval_extension.csv`, `same_cap_n16_references.csv`, and `validated_incumbents.csv`. The combined `stage6b2b_summary.json` includes saved parameters, provenance, numerical gates and diagnostic counts. A numerical failure yields a nonzero status after the report is written. Persisting optimization uncertainty stays in the report even when the numerical gate passes.
