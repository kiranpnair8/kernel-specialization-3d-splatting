# Stage 6C.2 — Isotropic learned-geometry developmental pilot

Stage 6C.2 learns two center coordinates and one log half-width per atom. The shared coefficient solve estimates a signed amplitude per atom and one intercept. The model retains the Stage 6C.1 domain, 4N+1 parameters, full support, unit peak, half-maximum convention and box constraints. All arithmetic is float64. Earlier 1D and Stage 6C.1 artifacts are read-only.

## Deterministic target protocol

| Fields | Development seed | Orientation (radians) | Held fixed within comparison | Varied |
| --- | ---: | ---: | --- | --- |
| Sharp and smooth straight boundary | 0 | 0.57 | Translation and both intensity levels | Step versus the cubic transition of total width 0.125 |
| Oriented textures | 2 | 1.12 | Translation, phase and contrast | 2, 8, or 16 nominal cycles |
| Thin and wide straight strip | 3 | 0.24 | Translation, phase metadata and both intensity levels | Half-width 1/32 or 1/8 |
| Curved thin strip | 4 | 0.68 | Half-width 1/32 and both intensity levels | Frozen curvature 0.6 in the Stage 6C.1 level-set coordinate |
| Smooth quadratic | 6 | Seeded metadata | Stage 6C.1 polynomial | One frozen control |

For textures the analytic argument is π·frequency·v + phase, where v is the signed normal coordinate after subtracting the target translation. The period in that coordinate is 2/frequency. Thus the nominal count is over a length-two traverse along the normal, while the number of ridges clipped by the rotated square can differ. All targets use background 0.2 and foreground 0.8 as their scaling levels. The exact seeded translation and phase and all other parameters are exported in the manifest and CSV. The curved width is measured in its level-set coordinate. Reserved confirmatory seeds remain unused.

## Optimization and numerical gates

The primary objective uses a shared analytic target partition with a fixed 1/16 background mesh and eight Gauss nodes per panel. The grid is generated once per target and reused across betas, initializations, and trial geometries. This avoids changes to the numerical objective from moving basis breakpoints during line searches. Inner SVD/BVLS/TRF solves use the original coefficient cap and projected KKT check. L-BFGS-B optimizes the reduced objective with analytical envelope derivatives. Independent TRF solves supply finite-difference checks, including active cap cases and a narrow near-boundary fixture. The Stage 6C.1 cusp check separately confirms the one-sided beta-1 slopes and the exact-center zero convention.

The best KKT-valid evaluation per attempt is saved even if the solver later stops or an invalid inner result interrupts the attempt. The objective evaluation ceiling counts initial and trial evaluations. Independent derivative-free Powell on the same initial geometry is applied at the three prespecified timing target/budget settings in the pilot. Its optional final derivative check is counted separately. We report the same-start MSE gap, gains across the primary restart bank, and projected gradient and KKT separately. Without the required comparison and adequate restart coverage, a stationary result is insufficiently checked. Observed gains and solver agreement are empirical diagnostics, not optimality bounds.

Each saved candidate is scored with the independent transposed fine Gauss and shifted uniform rules from Stage 6C.1. Independent quadrature subdivisions may include the frozen geometry. If the fitting/independent Gauss values agree and only the independent grid window fails, retain the original estimates and refine both shifted rules from 256 to 512 cells. The new window still includes both 256-cell estimates. The integration threshold stays 10⁻⁵, and the practical margin stays 10⁻⁴. The frozen fitting mesh is not an accuracy certificate for all possible trial geometries. The independently evaluated candidate ledger flags apparently superior failed trials for replay with their exact saved parameters, instead of silently promoting or dropping them.

For N=2, 4, 8 each complete primary configuration receives two matched lattice starts and six matched random starts (seeds 6200–6205). The random stream is indexed by N only. At each larger budget the previous validated incumbent is copied and padded with zero-amplitude atoms at deterministic farthest probe points. Check equality of predictions, independent MSE and bounds before refitting. Keep both the original feasible embedding and the refitted restart. Each admissible fixed lattice also provides a bounded fixed-reference solution. Report the nesting, reference and selection checks separately. A complete pilot is 81 configurations with 648 primary starts, up to 54 nested refits, and nine independent Powell attempts. No other restart expansion is automatic.

Case JSON is written atomically after each target/beta/budget setting. Resume checks the manifest and reuses the completed cases. Partial work within an incomplete case is rerun. Numerical failures are saved as evidence and are not retried by resume. The combined report includes descriptive budget curves as a table and representative saved reconstructions/residuals. It produces no ranking-reversal analysis.

## Local checkpoint and cost

- The reduced-objective gate passed 42 derivative comparisons, 21 with active coefficient bounds. Maximum absolute discrepancy was 3.26×10⁻⁹. The cusp convention checks also passed.
- The smoke used 460 objective evaluations and passed all nine numerical configurations, with all three N=2→4 embeddings. Maximum selected envelope was 2.34×10⁻⁶. Independent solver differences and stationarity flags remained visible.
- The 300-evaluation timing subset passed all nine cases in 97.6 s locally, using 1,450 objective evaluations. Its largest selected envelope was 1.98×10⁻⁶. All three N=8 thin-strip starts used their cap, so **300 is the proposed reviewed pilot ceiling**. The full run has not been launched.
- At fitting order 8 the N=2, 4 and 8 timing fixtures used about 71k, 66k and 75k nodes. Maximum traced objective-call peaks were about 12, 22 and 49 MB, and median-call maxima were about 20, 34 and 64 ms. At order 6, the corresponding peaks were about 7, 12 and 27 MB. Reduced checks use order 8 for production. The lower order is a timing probe only. Tracemalloc omits untracked native allocations. Independent checks record evaluation-grid storage separately.
- Applying measured per-evaluation costs and scoring overhead to the full 300-evaluation ceilings gives about **2.9 hours on the measured local CPU**. Earlier convergence, target geometry, solver behavior and CPU/BLAS performance will affect actual runtime. The pilot job requests one CPU, 8 GiB and eight hours.

## HPC execution

Use the existing Experiment 6 CPU environment with NumPy, SciPy, Matplotlib and mpmath. The validation artifact must pass Stage 6C.1 with the expected thresholds.

```bash
cd /home/rizk_lab/shared/kiran/kernel-specialization-3d-splatting
git switch experiment5-controlled-kernels
git pull --ff-only origin experiment5-controlled-kernels
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

VALIDATION=results/experiment6/stage6c1-20261203-161550/stage6c1_validation.json
BASE="results/experiment6/stage6c2-$(date +%Y%m%d-%H%M%S)"

python -m unittest discover -s experiments/tpami_kernel_approximation/tests -p 'test_*.py'
python -m experiments.tpami_kernel_approximation.run_stage6c2 --mode verify \
  --validation "$VALIDATION" --output "$BASE/verify"
python -m experiments.tpami_kernel_approximation.run_stage6c2 --mode timing --evaluations 300 \
  --validation "$VALIDATION" --output "$BASE/timing"
python -m experiments.tpami_kernel_approximation.run_stage6c2 --mode smoke \
  --validation "$VALIDATION" --output "$BASE/smoke"
```

Review the HPC timing and numerical reports before submitting the long pilot. Submit from this repository root with the CPU Conda environment active. The runner requires the matching passing timing report and an explicit ceiling no higher than the measured cap.

```bash
bash -n jobs/stage6c2_cpu.sh
mkdir -p jobs/logs
sbatch jobs/stage6c2_cpu.sh --validation "$VALIDATION" \
  --timing-report "$BASE/timing/stage6c2_summary.json" --evaluations 300 --output "$BASE/pilot"
```

For an interrupted pilot, append `--resume` to the same submission, with the same base path and inputs. Inspect `stage6c2_summary.json`, `mse_vs_budget.csv`, `restarts.csv`, `fixed_references.csv`, and `nested_checks.csv`. Smoke and pilot modes also export reconstruction and residual figures.
