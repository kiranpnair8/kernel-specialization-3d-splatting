# Stage 4C — Controlled Room pilot analysis

The three-beta, single-seed Room pilot completed on Tesla V100. The
reported iteration-2000 held-out results are:

| β | PSNR (dB) | SSIM | LPIPS | Primitives |
|---:|---:|---:|---:|---:|
| 1 | 25.608846 | 0.824217 | 0.378544 | 266,706 |
| 2 | 27.112460 | 0.853671 | 0.332013 | 433,692 |
| 4 | 26.476673 | 0.847921 | 0.335843 | 511,409 |

These are supplied aggregate pilot results. The analysis requires the
actual HPC run artifacts and validates their contents before analysis.

## Final-checkpoint collapse

The production loop runs forward/backward and reports training loss first.
Any `Scene.save` PLY snapshot is taken at that point. Densification and
pruning then run, followed by any scheduled opacity reset. Adam is stepped
only when `iteration < iterations`. The `chkpnt*.pth` is written after that
branch. The pilot disables native PLY saving and uses these checkpoints for
deferred evaluation. Consequently, the 3000 training loss describes
the pre-reset forward pass, but the held-out score describes the post-reset
state with no intervening optimizer update. See the vendored
`train.py:190–225`.

Reset replaces opacity by the inverse sigmoid of
`min(activated_opacity, 0.01)` and zeros the opacity Adam moments. This
suppresses alpha and increases background transmission at evaluation.
The supplied logs report that more than 98% of primitive opacities changed
in each run and final PSNR dropped to about 9–10 dB. The code ordering and
recorded intervention explain why the final checkpoint is a poor
end-of-training quality estimate. The existing artifacts lack a
same-iteration pre-reset render, so the reset's exact causal PSNR effect
cannot be separated from intervening optimization or the final
densification/pruning event. `reset_summary.csv` and the JSON record the
actual pre/post distributions. The optional CPU checkpoint check reads
opacity logits directly from the saved final checkpoints.

`GaussianModel.capture()` serializes active SH degree, primitive tensors,
densification buffers, main Adam state, and spatial LR scale. It omits
the exposure table and exposure Adam state, RNG state, and camera stack.
The pilot replays the initial exposure table/mapping before restoration
and disables exposure application (`train_test_exp=False`). Those omissions
cannot explain the reported collapse for this configuration. The
restored state is checked by a recapture digest. This is an evaluation
restore, rather than a guarantee of continuation equivalence.

For future runs, predeclare common quality checkpoints at ordinary
post-update iterations outside reset events and use the same convention
for all betas. If an endpoint coincides with a reset, explicitly log a
pre-reset evaluation snapshot and keep the post-reset training checkpoint
distinct. For quality relative to the intervention itself, capture paired
pre/post states at that same iteration and report a prespecified recovery
interval. Do not select the best-looking milestone after inspection.

## Local reconstruction analysis

- Original metrics come from the float-render per-view tables. Pairwise
  differences are left minus right. Higher PSNR/SSIM and lower LPIPS
  win. Exact equality is a view-level tie.
- The local analysis reads the quantized iteration-2000 PNGs. Ground
  truth is loaded from Room using the original PIL resize convention,
  then verified against the camera's RGB tensor hash. Render identity,
  dimensions, and view order are verified against the pilot metadata.
  PNG-local errors and float-render metrics are separate measurements.
- Absolute error maps show mean channel absolute RGB error in [0,1].
  All displayed maps use a shared [0,0.25] scale. Raw arrays retain values
  above that display limit. Winner maps compare mean RGB squared error
  per pixel or nonoverlapping 16, 32, and 64 pixel cells. Border cells
  are truncated to preserve every pixel. Ties occur when best and
  runner-up costs differ by at most τ, for τ = 0, 1e-5, and 5e-5.
- The oracle takes the minimum MSE in each cell independently of τ.
  It uses ground truth to choose reconstructors and is an optimistic
  diagnostic rather than a deployable method. Cell cost is weighted by
  pixel area when forming view MSE. Reported winner fractions include
  both unit counts and pixel area. Scene means weight each view equally.
  Relative scene oracle gain is the ratio of the mean MSE reduction to
  mean baseline MSE. Local CSVs retain per-view distributions.
- Confidence intervals use 2,000 paired whole-view bootstrap resamples
  with seed 2027. The same view draws are shared across comparisons;
  pixels and patches are never independently resampled. Figures show
  fixed views 0, 19, and 38, selected by index rather than performance.

The workload measure is a square-radius proxy, not a GPU operation or
tile count. The recovered β=1 sampled memory field remains separate from
direct peak memory. Any reported β=1 wall time outside the structured
summary is excluded from runtime comparisons. Checkpoint quality is
shown against each beta's native primitive count. Counts and support
policies differ, so the local comparisons are exploratory. Oracle gain
alone does not establish kernel specialization.

## CPU execution on HPC

```bash
cd /home/rizk_lab/shared/kiran/kernel-specialization-3d-splatting
git switch experiment5-controlled-kernels
git pull --ff-only origin experiment5-controlled-kernels
conda activate /home/rizk_lab/shared/kiran/envs/kernel_exp5

EXP=experiments/tpami_kernel_intervention
RUN=${RUN:?Set RUN to the completed Room pilot directory}
OUT="$PWD/results/exp5_room_stage4c/$(basename "$RUN")"
CUDA_VISIBLE_DEVICES="" python -u "$EXP/scripts/analyze_room_pilot.py" \
  --run "$RUN" --output "$OUT" --checkpoint-opacity
```

This uses NumPy, Pillow and Matplotlib. Omit `--checkpoint-opacity` to
skip CPU PyTorch checkpoint reads and use the observed reset telemetry
alone. Use `--images /path/to/room/images` only if the prepared images
moved. Results are written to a new directory outside the pilot and
dataset directories. Inspect `analysis_summary.json`, `reset_summary.csv`,
`heldout_paired_summary.csv`, `heldout_view_winner_summary.csv`,
`local_scene_summary.csv`, and the sensitivity and quality/workload
figures. Maps and raw error arrays are under `maps/`. No rerender or
training is involved.
