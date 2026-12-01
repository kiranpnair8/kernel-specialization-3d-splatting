# Stage 3D — Interpreting the extended gradient results

See [Stage 3E](stage3e_pilot_readiness.md) for the training-path GPU gates.

The supplied V100 summary for `5eb6da8` + `0e8f9f3` reports passes for the
original smoke/depth suites, all 18 nonunit-1.12 scale comparisons, all
β=1 exact-center comparisons, and all 18 dedicated antialiasing scale
comparisons. All 36 extended fixture invariants passed. Five-primitive
antialiasing covariance failures fell from 25 to 5 across betas. The
full extended verdict remains **failed**. The three HPC JSON reports
were unavailable in the local workspace, so the remaining individual
failures have no new measured root-cause verdict here.

## Read the three saved reports on CPU

```bash
cd /home/rizk_lab/shared/kiran/kernel-specialization-3d-splatting
git switch experiment5-controlled-kernels
git pull --ff-only origin experiment5-controlled-kernels
HIST=results/exp5_extended_gradients/run.VekY9W6m
RUN=results/exp5_stage3b/run.c4cw6FKH
python experiments/tpami_kernel_intervention/tests/analyze_stage3d_reports.py \
  --historical "$HIST/extended_gradients.json" \
  --corrected "$RUN/extended_gradients.json" \
  --focused "$RUN/stage3b.json" \
  --output "$RUN/stage3d_audit.json"
```

The standard-library utility requires neither PyTorch nor CUDA. It keeps the
recorded verdicts, includes failed secondary rows, and joins by beta,
fixture, parameter component, and objective. It maps three source-verified
aliases for the same underlying fixture and intervention. Historical primary
rows at a changed step are explicitly separated from same-step transitions.
For each failure the JSON retains the analytical gradient, all available
numerical estimates, realized perturbations, one-sided slopes, masks,
reference errors, and coarse-to-fine adjacent differences. Data absent from
the source reports stay absent or null. The output is a new file.

The classifier identifies recorded transitions as boundary effects and a
rounded-away scalar endpoint as a confirmed precision limitation of that
probe. It marks an exact β=1 cusp only when the stored slopes have opposite
signs, the analytical gradient is finite and near zero, and sampled
boundaries stay stable. This leaves the strict verdict intact. Associated
reference agreement is reported separately from the cause. Inherited
approximations and new defects require specific independent evidence, so
the utility does not assign either category from residual size alone.
Legacy confirmed defects are the nonunit scale and antialiasing chain rules
described in [Stage 3B](stage3b_gradient_root_causes.md).

## What “zero reference disagreements” covers

`gpu_stage3b_diagnostic.py` counts only rows with `primary=true`. Its
prescribed coverage is 75 scalar probes per beta and per objective, or
450 primary rows across three betas and separate RGB/depth objectives,
if every case completed. The audit counts actual finite references and
disagreements from the supplied file. Secondary rows reuse the same
analytical/reference gradients. They supply additional secants rather
than independent autograd checks.

Per beta and objective, that plan contains 21 scale components, 18 packed
covariance components, 12 screen-axis comparisons, 12 3D position
components, 8 quaternion components, and 4 opacity components. Coverage
is on selected fixtures and mostly primitive zero. The two overlapping
families of fixtures use either scale/rotation with RGB or packed
covariance with SH. There is no reference probe of RGB/SH coefficients,
individual overlapping screen-space means, or an overlapping
scale/rotation + SH fixture. The full extended suite still provides
finite-difference evidence for RGB/SH coefficients. The fixed-support
reference freezes center masks and depth order, uses float64 math, and
checks agreement under the stated tolerance. It does not reproduce tile
switches, CUDA float32 rounding, atomics, or the β=1 near-zero derivative
floor at positive q.

## Screen gradients and numerical precision

The screen placeholder is ignored by forward. CUDA backward reports the
gradient of the loss with respect to the projected NDC x/y coordinates,
using \(W/2,H/2\) to convert pixel derivatives and returning zero for z.
The proxy changes only the corresponding homogeneous projection column:
\(p_x \mapsto p_x + \delta p_w\). This holds the view-space covariance,
view depth, and SH direction fixed. Because forward divides by
\(p_w + 10^{-7}\), its ideal NDC displacement is
\(\delta p_w/(p_w + 10^{-7})\), before float32 rounding. The renderer's
pixel conversion is \(((v+1)S-1)/2\), returned as float32. The harness
uses the realized displacement for a single splat and records each
realized displacement for overlaps, where the nominal shift is the
denominator and backward sums the per-splat derivatives. This is a
directional test and can hide per-splat cancellation.

At pixel coordinate 16, a float32 ulp just above 16 is about \(1.9\times
10^{-6}\) pixel. In the 33-pixel fixture a \(2\times10^{-6}\) NDC step
spans only about 17 such ulps on that side before output rounding. Per-pixel
float64 subtraction protects the later reduction, but cannot recover bits
lost when the renderer stored RGB and depth as float32. Stable masks,
agreement with the float64 gradient, and widening or oscillating one-sided
slope gaps as the step shrinks support a precision explanation. They do not
prove one from JSON alone, since the reports contain reduced secants and
not the endpoint pixels. A follow-up can save endpoint pixels and compute
a weighted error budget using float32 ulps per pixel, tested against the
entire prespecified sweep. An example of an inherited approximation is
the conic-inverse backward denominator stabilizer. Assigning it as the
cause requires a comparison that isolates its contribution.

## Gate for a controlled pilot

The current evidence supports continued validation before pilot training.
Keep the intended configuration fixed at antialiasing off, unit modifier,
scale/rotation, SH, and the standard densification and pruning settings.
First audit the historical and corrected reports and review the existing
single-splat fixture for that exact renderer configuration by beta and
objective. Then use a deterministic overlapping fixture under the same
configuration, verifying the stable-mask float64 reference for position,
scale, raw quaternion, opacity, and SH. The prespecified primary step and
strict thresholds should remain the reported gate. If a primary check
fails, report all fixed-step evidence and independently demonstrate the
cause rather than substituting a passing step. For densification, verify
individual screen-space contributions on overlaps against a fixed-support
reference with independently perturbed projected means, followed by a
bounded integration smoke that crosses a scheduled densification/pruning
event and checks finite gradients and consistent optimizer/primitive
state for each beta. Renderer-only checks do not exercise those updates.

The unresolved failures and the missing validation on the exact
overlapping training path are blockers. This audit changes no CUDA or
training code and uses the existing reports without rebuilding.
