# Stage 3E — Training-path validation and pilot readiness

Both gates subsequently passed on V100. See [the Stage 4 Room pilot](stage4_room_pilot.md).

Stage 3D's HPC audit preserved the failed historical, corrected, and focused
verdicts. It found 127 failed rows, with 3 expected nondifferentiability cases
and 124 unresolved discrepancies. It established no new mathematical defect
or confirmed numerical precision limitation. The 450 selected primary
reference comparisons agreed, and 61 failed rows had a matching reference
probe. The single-primitive training-like fixture still failed 4, 3, and 3
checks for β=1, 2, and 4, respectively. Stage 3E adds two independent gates
for the narrower pilot path. The old results retain their original meaning.

## Gate A

Three visible anisotropic splats partially occlude one another in each
of two deterministic camera fixtures. The renderer uses degree-3 SH,
view-projected scale/rotation covariance, antialiasing off, and modifier 1.
It tests all 186 scalar entries per fixture and objective across world
positions, log-scales, raw quaternions, opacity logits, all SH coefficients,
and individual screen-space placeholders. Across two cameras, three betas,
and three objectives this yields 3,348 scalar gradient comparisons.
The objectives are signed RGB and inverse-depth probes and the default RGB
training loss, `0.8 L1 + 0.2 (1 − SSIM)`. CUDA uses the training environment's
SSIM backend. The reference uses differentiable PyTorch SSIM in float64.
Targets avoid L1's kink and the fixture certifies no RGB/SH clamp crossings.

The float64 reference differentiates the exponentiated scales, normalized
quaternions, sigmoid opacities, SH directional evaluation, perspective
covariance, and front-to-back RGB/inverse-depth compositing. It reuses the
vendored SH polynomial with independent PyTorch autograd. Its per-primitive
`means2D` variable enters just after the homogeneous divide, in NDC. It
moves only that primitive's projected center and never alters covariance,
view depth, world position, or the SH direction. This directly tests the
gradient the training renderer returns through its backward-only placeholder.

Acceptance requires every fixture and all comparisons to pass. CUDA
channel tags establish actual per-splat masks. The reference checks radii,
predicts the alpha mask inside the reconstructed tile rectangles, and
independently checks visible depth order. The same masks, order, and
visibility must hold at the two prespecified ±5e-5 combined raw-parameter
perturbations. The checker requires overlap, partial occlusion, positive
depth separation, and verifies the opacity cap, early termination, and
β=1 derivative floor are inactive. A detected branch change, center/floor
case, or numerical disagreement is reported and fails this gate. It does
not establish a new CUDA defect by itself.

Elementwise tolerances are fixed before execution and use
`abs(CUDA − reference) <= atol + rtol * abs(reference)`. Forward images
and loss use `(5e-6, 2e-5)`, allowing float32 output/compositing rounding.
The signed objective gradients retain the Stage 3 `(3e-4, 1e-2)` budget.
The mean-reduced training objective uses `(2e-6, 1e-2)`, with a tighter
absolute floor for the smaller gradients and the same relative allowance.
No step-size selection is involved in the gradient comparison.

## Gate B

The harness calls the vendored `train.training` loop with an in-memory
scene and records the run at its existing report and optimizer callbacks.
It uses the real high-level renderer, Adam, L1/DSSIM, model activations,
gradient accumulation, and densification/pruning implementation. All
three betas start from identical raw tensors, two camera observations,
optimizer settings, and seed. The experiment supplies model tensors
directly and starts at SH degree 3 so that eight iterations exercise the
full SH path. Dataset I/O, point-cloud initialization, viewer, and
checkpoint persistence are outside the smoke.

The synthetic initializer supplies the exposure mapping, per-camera
identity affine parameters, and `pretrained_exposures=None` that production
`Scene` normally obtains from `GaussianModel.create_from_pcd`.
`training_setup` still constructs both Adam optimizers and schedules.
The smoke checks the active camera's exposure and its scheduled learning
rate at every iteration. Exposure application is off with
`train_test_exp=False`, so the standard exposure Adam step and zeroing
execute without exposure gradients.

The smoke schedule runs eight iterations with a single event at four.
It uses `densify_grad_threshold=1e-8` and `percent_dense=.1` solely in the
smoke to make growth reachable. The fixture has small and larger splats
and one seeded below the ordinary 0.005 opacity-prune threshold. It does
not inject densification gradients or call clone, split, or prune directly
to force the result. Pilot hyperparameters remain separate.

Each beta must finish all eight backward passes and seven Adam step calls
with finite loss, render/depth, model parameters, gradients, screen-space
gradients, densification buffers, and Adam state. Activated scales must
be positive, rotations unit length, and opacities in (0,1). Adam's live
parameter identities and moment shapes must match the current model
before and after resizing. The scheduled event must accumulate nonzero
screen-space gradients and produce real growth (clone or split), real
final pruning, exact count accounting, and at least one later Adam step
that changes XYZ. The JSON reports clone additions, split children,
removed split parents, and final removals separately. A zero count does
not confer coverage for that operation. Exposure, depth-supervised
training, opacity reset, and large/visible-radius pruning are outside
this smoke. The separate Gate A depth objective tests renderer backward.

## Execute on the V100

```bash
cd /home/rizk_lab/shared/kiran/kernel-specialization-3d-splatting
git switch experiment5-controlled-kernels
git pull --ff-only origin experiment5-controlled-kernels
conda activate /home/rizk_lab/shared/kiran/envs/kernel_exp5
module load cuda/12.3

EXP=experiments/tpami_kernel_intervention
PREVIOUS=results/exp5_stage3b/run.c4cw6FKH/stage3b.json
RUN=$(mktemp -d results/exp5_stage3b/stage3e.XXXXXXXX)
HASH=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["extension_sha256"])' "$PREVIOUS")
BUILD=$(python -c 'import json,pathlib,sys; print(pathlib.Path(json.load(open(sys.argv[1]))["package"]).parent.parent)' "$PREVIOUS")

python "$EXP/tests/gpu_training_path_validation.py" \
  --rasterizer-dir "$BUILD" --expected-extension-sha256 "$HASH" \
  --output "$RUN/gate_a.json"
python "$EXP/tests/gpu_bounded_training_smoke.py" \
  --rasterizer-dir "$BUILD" --expected-extension-sha256 "$HASH" \
  --output "$RUN/gate_b.json"
```

The commands expect the in-place corrected build recorded in the Stage 3B
report. If the same binary is available through normal Python imports
instead, omit `--rasterizer-dir`. Both CLIs verify the exact binary hash.
A missing binary or mismatched hash blocks the run. Gate B additionally
uses the already installed training dependencies.

Advance only after both reports pass for β=1, 2, and 4. A pass supports a
bounded controlled pilot under this configuration. It does not erase the
historical failures, certify optional renderer configurations, or provide
research performance evidence. Local CPU tests cover the reference and
reporting logic. Real CUDA gradient and training execution remain pending.
