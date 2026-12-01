# Stage 4 — Controlled Room pilot

## Recover the existing β=1 pilot

The `cc751c4` run reportedly completed β=1 training on gpu004 before checkpoint
loading stopped. The checkpoint tuple can contain NumPy scalars in
`spatial_lr_scale` (the COLMAP normalization radius) and in the XYZ Adam
parameter group's scheduled learning rate. The shared initialization snapshot
also stores the radius. The loader keeps `weights_only=True` and temporarily
registers NumPy dtype metadata and two callable scalar decoders under the
legacy and current pickle names. Both decoders accept only one float32 or
float64 scalar payload. [PyTorch 2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/_weights_only_unpickler.py#L119-L124)
resolves safe globals from callable attributes. Tuple aliases require
PyTorch 2.6 and caused the earlier recovery attempt to stop while loading
`shared/initial.pt`.
Unrestricted pickle loading is never used. Use this only on the locally
generated run artifacts. An allowlist expands what the restricted unpickler
may construct and is not a sandbox for arbitrary inputs.

Recovery verifies the original manifest, extension hash, dataset and
camera hashes, shared tensors, exact observed sequence, all sampled
iterations, topology accounting, final reset and opacity evidence, and
the presence of all four checkpoints. Each checkpoint must restore with
its expected iteration, SH degree and primitive count. Existing finite
parameter and Adam checks and the full recapture digest still apply.
Missing evidence stops recovery with a specific error. A new evaluation
directory is used if the old one already exists. Existing training logs
and checkpoints are preserved. Training wall time that was never written
to structured telemetry remains null. Sampled peak allocation is labeled
separately. The recovery summary prints and saves upper-saturation counts
from the actual opacity log. The reported β=1 audit on gpu004 found upper
saturation in 101 of 117 sampled rows, first at iteration 1415, with a
maximum of 131 exact-one activations and a maximum fraction of
`0.0003349158747568025`. This confirms finite upper saturation during the
successful training run. The original failed run remains unclassified.

Inside the existing gpu004 tmux session, set `RUN` to the exact existing
pilot directory. The `find` command lists candidates if the variable from
the original launch is unavailable.

```bash
cd /home/rizk_lab/shared/kiran/kernel-specialization-3d-splatting
git switch experiment5-controlled-kernels
git pull --ff-only origin experiment5-controlled-kernels
conda activate /home/rizk_lab/shared/kiran/envs/kernel_exp5
module load cuda/12.3

EXP=experiments/tpami_kernel_intervention
find "outputs/$EXP" -path '*/beta1/chkpnt3000.pth' -print
RUN=/absolute/path/to/the/existing/room_seed42_opacity_audit_run
SOURCE=results/exp5_stage3b/run.c4cw6FKH/stage3b.json
BUILD=$(python -c 'import json,pathlib,sys; print(pathlib.Path(json.load(open(sys.argv[1]))["package"]).parent.parent)' "$SOURCE")
export PYTHONHASHSEED=42
python -u "$EXP/scripts/room_pilot.py" --recover --output "$RUN" --rasterizer-dir "$BUILD"
```

The command completes β=1 evaluation, runs absent β=2 and β=4 using the
saved initialization and camera order, and writes `comparison.json`.
If β=1 evaluation already completed, recovery checks its provenance,
checkpoint hashes, primitive counts, ordered per-view metrics, aggregate
values, and rendered files before skipping it. Incomplete β=2 or β=4
training with missing completion evidence is moved intact to a unique
`partial_attempts/` subdirectory after shared manifest verification.
The archive records the reason, and the replacement starts at iteration
zero. Contradictory evidence or an invalid existing evaluation summary
stops recovery. β=1 training is always preserved. When retrying evaluation, preserve an existing
`comparison.json` separately if it was produced by an earlier CPU-only
incomplete-run audit. The recovery command will not replace it.

The timing callback is owned by one training attempt and bound to its
JSONL stream for the duration of the vendored training call. Each sampled
iteration starts after a CUDA synchronization in the learning-rate
callback. Its row is flushed after another synchronization at the next
learning-rate callback, or immediately after successful training return
for the final iteration. This captures the optimizer and checkpoint work
that occurs after the training report callback.

## Opacity-monitor follow-up

The first reported pilot initialized 112,627 splats and saved the 500 and
1000 checkpoints before the strict synthetic opacity check stopped shortly
after iteration 1400. The traceback did not distinguish lower/upper
saturation from NaN, Inf or an out-of-range value. The historical failure
is therefore unclassified. The rerun uses a new directory and starts at
iteration zero with the same seed and camera-plan generation.

A finite float32 logit can yield an exact sigmoid endpoint. CPU PyTorch
reproduces sigmoid(20)=1 and sigmoid(-1000)=0 with zero raw gradients.
For all three kernels, CUDA caps per-pixel alpha at 0.99, so backward
division by `1-alpha` stays bounded away from zero. The existing CUDA
backward uses its historical alpha-cap treatment. This safety check
does not certify its derivatives at clipping boundaries. For β=1/4,
zero opacity is culled before the support logarithm and opacity one yields
a finite `log(255)`. β=2 retains its fixed radius and skips zero-alpha
pixels. The reset uses `inverse_sigmoid(min(opacity, .01))`. One is mapped
to an interior value before taking the log, whereas zero would map to
negative infinity if it survived to reset. The monitor conservatively
rejects zero even when the next opacity prune might remove it.

Before real training, each beta must pass an endpoint probe on the exact
validated CUDA binary, including finite RGB/depth outputs and gradients,
zero contribution at zero opacity, positive coverage at opacity one, and
the expected reset distinction. The pilot accepts opacity one only with
finite float32 logits that reproduce that sigmoid endpoint and finite
zero raw gradients wherever a backward gradient exists. It still
rejects nonfinite or out-of-range values, unsafe zeros, and nonfinite
gradients or Adam state. No parameters are clamped by the monitor.
Gate B retains its original open-interval policy.

`opacity_boundary_preflight.json` records the probe outcome.
`beta*/opacity_diagnostics.jsonl` records finite extrema and quantiles,
endpoint counts/fractions, invalid counts, raw opacity gradients and
Adam checks. It is sampled at training log intervals, saturation count
changes, resets and restored checkpoints. Validation failures append
and sync their diagnostic row before propagating the exception. The
documented submission command uses a fresh output directory.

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
