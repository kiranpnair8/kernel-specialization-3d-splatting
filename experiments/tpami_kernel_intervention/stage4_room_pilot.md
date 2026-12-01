# Stage 4 — Controlled Room pilot

The reported Tesla V100 Stage 3E runs passed Gates A and B for β=1, 2,
and 4. Gate B exercised cloning, splitting, final pruning, and subsequent
XYZ updates. The Stage 3 historical failures retain their original verdicts.
This pilot tests feasibility and stability on real input.

## Inputs and controls

The Room baseline job and Room multi-seed manifest use
`datasets/mipnerf360/room`. This pilot uses the same prepared `images`
and `sparse/0` paths. It requires the existing `points3D.ply` so the
COLMAP loader does not need to write to the dataset. The vendored Room
loader's `--eval` split holds out every eighth sorted camera and the
launcher requires 39 held-out views. Resolution is explicitly `-r 1`
at the prepared Room resolution. Images reside in CPU memory and are
transferred to CUDA by the normal training loop. The manifest records
the resolved image path, dimensions, camera transforms and GT hashes.

The launcher runs the actual vendored training loop in a single
allocation, sequentially for β=1, 2, and 4. It initializes one production
`Scene` with seed 42, saves a shared initialization snapshot, and clones
the same raw tensors, exposure table, and scene extent into each run.
It verifies their digest before training. Adam state starts empty for all
runs. It precomputes 3,000 camera draws from a separate RNG seeded with
42, using the default without-replacement camera stack rule. During
training it checks each draw against the actual camera identity. This
keeps camera order fixed even when kernel-dependent split counts consume
different numbers of Torch RNG draws. The initialization and camera-plan
hashes, observed camera sequences, Python/PyTorch/CUDA provenance, full
optimizer settings, and exact CUDA extension hash are recorded.

The run uses standard Adam, the default learning rates and densification
thresholds, RGB L1/DSSIM, standard SH scheduling, antialiasing off, unit
scale modifier, and no hard primitive cap. It retains the optimizer-step
and densification order in the vendored training loop. Default
densification runs at iterations 600 through 3000 in increments of 100.
The only opacity reset is scheduled at 3000 and the harness verifies the
call and records the number of changed opacities. Size-based pruning
requires an iteration strictly greater than the 3000 opacity-reset
interval, so it is outside this pilot. The standard loop skips the final
optimizer step, so these runs do not exercise continued training after
the final opacity reset.

**Support policy.** β=2 retains the original rounded 3σ Gaussian tile
radius. β=1 and 4 use an opacity-dependent radius derived from the
`1/255` alpha cutoff and the largest projected covariance eigenvalue bound.
This changes tile workload and can affect visibility and densification,
so the intervention includes the current support policy. Radius summaries
and square-footprint size are observable proxies. Actual tile-list lengths,
evaluated splat/pixel pairs, and early-termination counts are unavailable
from the public renderer API.

## Outputs and acceptance

- `manifest.json` and `shared/` contain run settings, the initial model,
  camera split, and precomputed camera schedule.
- Each `beta*/training.jsonl` logs iteration 1 and each 100th iteration.
  It records total/L1/DSSIM loss, renderer-backward CUDA event time,
  synchronized per-iteration wall time, peak
  allocated and reserved CUDA memory, visible counts, and opacity, scale,
  screen-gradient and radius distributions. These measurements are for
  the sampled iteration before its densification/optimizer update.
  Finite-value and model checks run every iteration. Per-beta wall time
  includes training instrumentation and checkpoints. Evaluation is timed
  separately and the LPIPS network is moved off the GPU during training.
- `beta*/topology.json` records actual clone, split-child, split-parent,
  and final-prune counts plus opacity reset observations. A scheduled
  operation with a zero count receives no topology coverage credit.
- Checkpoints at 500, 1000, 2000, and 3000 come from the production loop,
  **after** each iteration's scheduled topology changes and optimizer
  handling. Each checkpoint is loaded through the production restore
  method and checked by a recapture digest covering model tensors and
  Adam state. The unused exposure table is replayed separately because
  it is outside upstream capture. This validates restore for evaluation.
  It does not validate bitwise resumed training.
- `beta*/evaluation/iter*/` stores rendered PNGs and per-view PSNR, SSIM,
  and LPIPS (vendored VGG v0.1) for all held-out views and a fixed, evenly
  spaced 12-view training subset. Metrics use float renders before PNG
  quantization. LPIPS requires the VGG and LPIPS weights available to the
  vendored implementation (cached or downloadable from the allocation).
- `comparison.json` checks all three complete runs, shared hashes,
  observed camera orders, restored milestones, positive counts and
  finite metrics. It summarizes feasibility with no quality ranking.

Accept the pilot only if all three runs finish 3,000 iterations with
finite values, the expected split, shared state and camera order, the
validated extension, the expected topology/reset schedule, and valid
checkpoint roundtrips and evaluation metrics at every milestone.
Differences in metric values or primitive counts are observations.
One scene, one seed and a partial training budget cannot establish
kernel superiority. CPU tests exercised the camera scheduler and
report validation. Real initialization, training and evaluation are
pending HPC execution.

## HPC execution

Submit from the project root. The job targets the same V100 node as the
Room 3DGS baseline and uses `kernel_exp5`. It imports the byte-identical
corrected extension from the Stage 3B build. If that directory has been
cleaned up, point `BUILD` to a surviving in-place copy of the same
validated binary. An import or hash mismatch blocks training.

```bash
cd /home/rizk_lab/shared/kiran/kernel-specialization-3d-splatting
git switch experiment5-controlled-kernels
git pull --ff-only origin experiment5-controlled-kernels

EXP=experiments/tpami_kernel_intervention
PREVIOUS=results/exp5_stage3b/run.c4cw6FKH/stage3b.json
BUILD=$(python -c 'import json,pathlib,sys; print(pathlib.Path(json.load(open(sys.argv[1]))["package"]).parent.parent)' "$PREVIOUS")
test -d "$BUILD"
mkdir -p jobs/logs "outputs/$EXP"
RUN="$PWD/outputs/$EXP/room_seed42_$(date +%Y%m%d_%H%M%S)"
sbatch "$EXP/jobs/room_pilot.sh" "$RUN" "$BUILD"
```

Inspect `jobs/logs/exp5_room_pilot_<jobid>.out` and the corresponding
`.err`, then read `$RUN/comparison.json`. If training stops after the
manifest exists, the following CPU-only command identifies incomplete
betas. Use a new output directory to rerun the full sequential job.

```bash
python "$EXP/scripts/room_pilot.py" --report-only --output "$RUN"
```
