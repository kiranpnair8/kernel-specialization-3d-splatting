# Stage 3 — Extended renderer gradient validation

Stage 1 passed on a Tesla V100. Stage 2 at
`ff10632785690bdcf6a8a54ff1359cda357adea2` recorded zero cross-renderer
forward difference and backward differences below `1.14441e-05` on its
fixtures. This stage adds separate finite-difference checks against the
controlled renderer's own forward pass for β = 1, 2, and 4.

## Coverage

The suite uses the deterministic Stage 2 fixtures, with degree-3 SH added
using seed 503. It covers single splats, overlapping splats, two camera
configurations, reversed primitive depth order, anisotropy, behind-camera
culling, antialiasing on and off, both covariance construction paths, and
both appearance paths. The overlap fixtures include an opacity of 0.85.
Three additional single-splat fixtures isolate the exact center, near-center,
and near-cutoff behavior. A separate scale probe uses `scale_modifier=1.12`.

It checks RGB and inverse-depth objectives separately with dense upstream
gradients. For the first primitive of each applicable fixture it compares
every component of position, opacity, packed covariance (`xx, xy, xz, yy,
yz, zz`), scale, quaternion, precomputed RGB, and all 48 degree-3 SH
coefficient/channel entries. It also checks position and opacity for the
other primitives and exact zero gradients across all inputs for the
behind-camera primitive. Quaternion perturbations apply to the direct
rasterizer argument, with a normalized quaternion as the center. The test
does not differentiate the Gaussian model's separate rotation normalization.

The screen-space placeholder is write-only in backward. The finite-difference
probe instead adds an NDC translation to the projection matrix and holds
view-space covariance, depth, and SH direction fixed. It compares the NDC
axis derivative to the sum of returned screen-space gradients, which reduces
to a per-primitive check for the single-splat cases. It also verifies that
the unused screen-space z gradient is zero. Overlapping fixtures check the
sum, rather than individual screen-space gradients under independent motion.

## Numerical method and report

- The primary steps are fixed before execution at `5e-5` for geometry and
  opacity (the Stage 1 step), `1e-5` for NDC shifts (small relative to one
  pixel), and `5e-4` for RGB/SH coefficients (appearance changes locally
  linearly away from clamping, so a larger step improves float32 resolution).
  Output tensors are subtracted per pixel in float64 before weighted reduction.
  Scalar-parameter secants use the actual float32 endpoint separation.
- The center and near-center screen-space probes and the near-cutoff opacity
  probe report a fixed sweep at one fifth and ten times the primary step.
  The secondary steps never replace the primary verdict. The β=1 exact-center
  screen-space probe verifies the zero symmetric subgradient and opposite
  one-sided slopes. The near-cutoff fixture must show a boundary crossing at
  its primary opacity step.
- At each endpoint, channel-tagged renders expose actual per-splat contributions.
  The suite checks alpha-cutoff flips within shared tiles, changes in tile
  coverage and visible contributions, visibility, visible depth order, and
  SH clamping. In these fixtures the opacity cap and early transmittance exit
  are inactive. Boundary-crossing secants are reported separately. Agreement
  of the sampled masks is evidence about those samples only.
- The fixed absolute and relative tolerances are `3e-4 + 1e-2 * abs(analytical)`
  on the scalar gradient. The absolute allowance covers cancellation near
  zero and float32 output noise amplified by small steps. The relative
  allowance covers the secant approximation and accumulated rounding for
  larger gradients. A primary local discrepancy, nonfinite primary endpoint,
  failed invariant, or missing active local coverage for any beta,
  parameter class, and objective yields a nonzero exit. JSON retains each
  analytical/numerical pair, absolute and relative errors, both one-sided
  slopes, boundary counts, and per-parameter maxima and 95th percentiles.
  Relative error is undefined when the analytical derivative is zero.

## Findings from source inspection

See [Stage 3B](stage3b_gradient_root_causes.md) for the confirmed derivations,
the subsequent shared backward corrections, and the targeted rerun.

Two inherited chain-rule concerns are deliberately visible in this suite.
The antialiasing backward in `computeCov2DCUDA` appears to evaluate the
determinant-ratio derivative with covariance diagonal entries that already
include the 0.3 filter. The forward ratio differentiates with respect to
the unfiltered entries. In `computeCov3D`, the backward uses
`s = scale_modifier * scale` but writes a scale gradient without explicitly
multiplying by `scale_modifier`. The main fixtures use the ordinary
`scale_modifier=1`, and a dedicated nonunit probe reports the discrepancy
if it occurs. Both implementation paths were shared with original 3DGS in
Stage 2, so equivalence did not independently check these derivatives.
Stage 3 GPU measurements are pending.

Local CPU tests cover deterministic inputs, parameter enumeration, screen
projection shifts, cutoff fixture setup, classification, and report
aggregation. Saturated alpha, early termination, full training, and
densification decisions remain outside this suite's validation.

## Run on a V100

```bash
cd /home/rizk_lab/shared/kiran/kernel-specialization-3d-splatting
git switch experiment5-controlled-kernels
git pull --ff-only origin experiment5-controlled-kernels
conda activate /home/rizk_lab/shared/kiran/envs/kernel_exp5
module load cuda/12.3
EXP=experiments/tpami_kernel_intervention
RUN=$(mktemp -d "${TMPDIR:-/tmp}/exp5-extended-gradients.XXXXXXXX")
python "$EXP/tests/gpu_extended_gradient_validation.py" --output "$RUN/extended_gradients.json"
```

Use the already validated Experiment 5 extension. The report records the
loaded package and CUDA binary paths, the binary hash, the repository
revision, and GPU and PyTorch versions. The suite does not install or
rebuild the extension.
