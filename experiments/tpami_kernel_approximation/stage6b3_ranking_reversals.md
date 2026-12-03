# Stage 6B.3 — Developmental scientific analysis

Stage 6B.3 reads the passing final closure, targeted search, recovery, original expanded pilot, and Stage 6A summary. The analysis verifies their recorded SHA-256 relationships and audits the 102 saved incumbents. Integrated MSE and numerical envelopes come from the final closure. Parameter and optimization provenance come from the corresponding saved incumbent and restart tables. Missing condition numbers stay blank. No coefficients are fit and no optimizer is run. The representative figures only evaluate saved functions for plotting.

## Rules

- For a beta pair, signed delta is left-minus-right MSE. Use the sum of the two validated integration envelopes as a conservative numerical allowance. A direction is resolved if the gap exceeds that allowance. A practical direction requires the gap to exceed the allowance plus 10⁻⁴. A gap whose full allowance stays inside the margin is reported separately from an unresolved sign or a margin-boundary case. None is treated as demonstrated equivalence.
- Count every target/budget/beta-pair once. A contrast reverses practically when both target gaps qualify and have opposite signs. Report all covered best-found contrasts, the subset where all four fits are empirically stable, and the sensitivity excluding any practically optimization-sensitive fit. Missing coverage remains explicit. Several historical width-ratio rows may point to the same learned contrast.
- Keep Stage 6A unrestricted comparisons separate from the capped fixed references verified by the closure. Historical reproduction follows the original practical-margin rule and requires exactly 42/225 reversals. Since only the interval targets extend to N=16, the five developmental contrasts yield 63 available unique learned contrasts out of 75 specified. Reporting both denominator types avoids treating repeated historical width ratios as learned replicates.
- The interval tables preserve the absolute MSE decision rule and add descriptive MSE divided by target variance. The foreground fraction is the interval half-width on [−1, 1]. For this binary field the variance is 0.6² times foreground fraction times its complement. The normalized statistic does not remove the foreground-area confound or establish equal task difficulty.
- The reliability audit preserves the original, recovery, targeted, and final classifications. For the originally flagged N=16 configuration, passing closure clears the historical numerical issue and reapplies the same targeted reliability rule to the saved gains and stationarity. It introduces no new search evidence. Elsewhere the recovery counts can rise because frozen reselection recomputes diagnostic coverage, including the saved N=1 check even if it produced negligible improvement. During the expanded pilot a new N=1 diagnostic only refreshed the class when improvement over the incumbent crossed the stability threshold. Per-row counterfactuals audit how much of the stable-count change comes from the recovered N=1 diagnostic versus paired-baseline or other label changes. Separate columns record actual new targeted attempts.

## Run on HPC

```bash
cd /home/rizk_lab/shared/kiran/kernel-specialization-3d-splatting
git switch experiment5-controlled-kernels
git pull --ff-only origin experiment5-controlled-kernels
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

python -m unittest discover -s experiments/tpami_kernel_approximation/tests -p 'test_*.py'
python -m experiments.tpami_kernel_approximation.analyze_stage6b3 \
  --closure results/experiment6/stage6b2b-closure-20261203-154604/stage6b2b_closure.json \
  --targeted results/experiment6/stage6b2b-20261203-130038/targeted/stage6b2b_summary.json \
  --recovery results/experiment6/stage6b2a-20261203-125011/stage6b2a_recovery.json \
  --pilot results/experiment6/stage6b2-20261203-122013/pilot/stage6b2_summary.json \
  --stage6a results/experiment6/stage6a-20261201-163519/stage6a_summary.json \
  --output "results/experiment6/stage6b3-$(date +%Y%m%d-%H%M%S)"
```

Use an existing CPU environment with NumPy, SciPy, Matplotlib and mpmath. The destination must be new. Read `scientific_report.md` alongside the authoritative registry, pairwise gaps, learned reversals, fixed correspondence, and reliability CSVs. The six figures are written as PDF and PNG. Original artifacts remain read-only.

The final HPC artifacts are unavailable locally. Scientific interpretation is produced from those artifacts on HPC. The local end-to-end test used the reproduced Stage 6A summary and a synthetic schema-matched Stage 6B registry to exercise validation, summaries, tables, figures, and call paths. The synthetic learned results have no scientific interpretation.
