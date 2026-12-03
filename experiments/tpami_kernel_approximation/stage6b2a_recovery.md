# Stage 6B.2a — Targeted numerical recovery

The follow-up using the validated HPC recovery is documented in [Stage 6B.2b](stage6b2b_targeted_reliability.md).

## Evidence and scope

The supplied HPC report describes two failed N=8 beta-1 interval configurations. Their saved training and refined Gauss MSEs agree to about float64 precision, while the legacy independent uniform grids differ by more than 10⁻⁷. This pattern differs from Stage 6B.1, which had errors in fitting quadrature. The source HPC JSON containing the six saved parameter vectors is unavailable in the local checkout. The procedure below verifies the cause candidate by candidate on HPC. The historical verdict remains 94/96 and the original run is retained.

The legacy independent evaluator divides each panel into nominally uniform cells at the specified whole-domain density. It evaluates two symmetric interior nodes per cell at offsets 0.25 or 0.125 about the midpoint, with equal weights. Panel boundaries include target jumps, atom centers, and geometry-scaled shoulders. These divisions prevent cells from straddling known jumps or beta-1 centers. At narrow widths, a rapidly varying residual on either side can still be integrated inaccurately. As an example from the supplied data, on the thin-interval rejected candidate the absolute errors relative to the refined Gauss value are about 1.10×10⁻⁷ at 8,192 cells, 2.99×10⁻⁸ at 16,384 with offset 0.25, and 9.72×10⁻⁸ at 16,384 with offset 0.125. The offset matters because these are distinct quadrature rules. Agreement between training and evaluation Gauss rules motivates checking the uniform rules against a third integrator before interpreting the flags.

## Replay and decision rule

- Replay the historical training, shifted 64-node Gauss, coarse, fine and shifted uniform estimates with the frozen centers, physical half-widths and coefficients. Check historical envelopes and flags. The replay tolerance of 5×10⁻¹³ checks saved float64 provenance. It is separate from the original 10⁻⁷ accuracy gate.
- Sweep the historically flagged candidates and the selected fallbacks for affected configurations at 8,192, 16,384, 32,768, 65,536 and 131,072 nominal cells, using both offsets at each scale. Use adaptive quadrature with explicit splits at target discontinuities and atom centers. Evaluate the adaptive integrand with a separate scalar kernel implementation and compensated summation. Output local panel discrepancies and residuals so the concentration of uniform-grid error can be inspected around centers and target interfaces. Compare vectorized float64 residuals against a 60-decimal calculation at panel endpoints and interior probes to audit cancellation. The precision probes sample pointwise behavior. The adaptive integral supplies the independent MSE check.
- Start the revised gate with both offsets at 8,192 and 16,384 cells. Take the maximum of fitting-to-refined-Gauss disagreement, the largest uniform-to-refined-Gauss disagreement in the two-level window, and the spread among the four uniform estimates. On failure, double resolution and repeat. The coarser level is always retained in the current decision window. The full historical estimates and all attempted resolutions stay in the report. A candidate still unresolved at the ceiling is rejected. Historical flags require independent adaptive agreement and finest-grid confirmation before recovery. The 10⁻⁷ threshold and 10⁻⁴ practical margin are unchanged.
- Replay every saved restart with parameters and all capped fixed-reference fits. Independently check finite parameters and the original bounds. Select the lowest refined Gauss MSE among the revalidated saved feasible candidates, with the historical selection preserved in a float64 replay tie. Recompute numerical verdicts, cross-budget monotonicity and same-cap reference checks. Retain the original and revised optimization flags. These checks cover the saved candidate pool. A newly recovered lower-budget fit would not retroactively add new warm starts to the saved higher-budget runs. A monotonicity violation would therefore remain visible.

## Local verification

Frozen synthetic N=8 beta-1 fits on both unchanged interval targets reproduced under-resolution without coefficient refits. Their legacy envelopes were 6.44×10⁻⁷ and 6.56×10⁻⁷. The two-resolution envelopes dropped to 3.41×10⁻⁸ and 3.46×10⁻⁸ by 131,072 nominal cells, and the adaptive and high-precision probes supported the diagnosis. Regression tests also cover beta 2 and 4, rejection when the first grid pair is forced, preservation of the historical flag, and reselection of a previously rejected candidate.

The saved local Stage 6B.2 timing replay passed all 27 numerical, monotonicity and same-cap checks. It had no historical grid flags and kept every selected incumbent. This exercises the real saved schema, while the synthetic fixtures exercise the recovery path. It does not establish the revised verdict on the 96 HPC configurations. No optimization or ranking analysis ran.

## Run on HPC

Use the Experiment 6 CPU environment with NumPy, SciPy and mpmath. The output directory must be new.

```bash
cd /home/rizk_lab/shared/kiran/kernel-specialization-3d-splatting
git switch experiment5-controlled-kernels
git pull --ff-only origin experiment5-controlled-kernels
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

python -m unittest discover -s experiments/tpami_kernel_approximation/tests -p 'test_*.py'
python -m experiments.tpami_kernel_approximation.recover_stage6b2 \
  --input results/experiment6/stage6b2-20261203-122013/pilot/stage6b2_summary.json \
  --output "results/experiment6/stage6b2a-$(date +%Y%m%d-%H%M%S)"
```

The terminal summary reports the original sensitive count, adaptive confirmations, revised case counts, selection changes and the gate. Inspect `stage6b2a_recovery.json`, `selection_recovery.csv`, `focused_grid_sweep.csv` and `focused_local_panels.csv`. A failed gate returns a nonzero status after writing its report. The input remains read-only.
