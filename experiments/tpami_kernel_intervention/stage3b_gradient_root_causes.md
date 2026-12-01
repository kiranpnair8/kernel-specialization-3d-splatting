# Stage 3B — Gradient root causes and targeted validation

See [Stage 3D](stage3d_gradient_validation.md) for the CPU audit of the saved
reports and the validation gate for pilot training.

The Stage 3 V100 run at `ad06cfa` reported failed numerical checks for
all three betas. The reported fixture invariants passed, and no RGB
coefficient or SH coefficient comparisons failed. The HPC report is
`results/exp5_extended_gradients/run.VekY9W6m/extended_gradients.json`.
The numerical excerpts supplied with this task were available locally.
The four historical primary exact-center rows themselves were not.

## Two inherited defects

The pristine rasterizer at `9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0`
has the same `backward.cu` blob as the pre-intervention vendor snapshot
`4e7b753` (`006b1ef77d08eb21d6b083f567e44dc1c2f8e802`). A diff from
that snapshot to the Stage 3 revision shows no changes inside either
of the affected preprocessing functions.

**Nonunit scale modifier.** The Stage 3 fixture uses `m=1.12`. Across all
18 reported failures the numerical-to-analytical ratio was 1.11551–1.12675,
with stable contribution masks. The forward path constructs
\(M=\operatorname{diag}(m s)R^\top\) and \(\Sigma=M^\top M\), where
\(s\) is the rasterizer scale argument and \(R\) is the quaternion matrix.
If \(u=m s\), then \(\partial L/\partial s_i=m\,\partial L/\partial u_i\).
The prior implementation returned the gradient of \(u\). The controlled
backward now applies \(m\) to those three scale gradients. The quaternion
path already uses \(u\) and stays as before. See
`cuda_rasterizer/forward.cu:115` and `cuda_rasterizer/backward.cu:325`.
CPU autograd independently reproduces this relationship at 0.8, 1.0,
1.12, and 1.5. The V100 sweep checks those same four settings.

**Antialiasing.** Let \(C=\begin{bmatrix}x&z\\z&y\end{bmatrix}\) denote the
unfiltered projected covariance, \(h=0.3\), \(A=xy-z^2\), and
\(D=(x+h)(y+h)-z^2\). The forward opacity compensation is
\(o_e=o\sqrt{\max(2.5\times10^{-5}, A/D)}\), and the conic uses
\((C+hI)^{-1}\). See `cuda_rasterizer/forward.cu:215`.

The quotient rule gives the derivative of \(A/D\) with respect to the packed
entries \((x,z,y)\):

```text
h / D² · [ y(y+h)+z², −2z(x+y+h), x(x+h)+z² ]
```

Above the floor this vector multiplies
\((\partial L/\partial o_e)\,o/(2\sqrt{A/D})\). At or below the floor the
covariance contribution from opacity compensation is zero. The opacity
derivative still multiplies by the clipped square root. The prior kernel
evaluated the closed-form quotient derivative after adding \(h\) to
\(x,y\), effectively differentiating the ratio at \(C+hI\). The corrected
kernel preserves the raw entries for this derivative and uses the actual
filtered determinant as the denominator. The conic-inverse backward,
including its denominator stabilizer, stays as before. See
`cuda_rasterizer/backward.cu:148` and the correction at line 228.

The off-diagonal derivative above already accounts for both symmetric
entries. In matrix form its two positions each receive half of this scalar.
For the projection \(C=T^\top\Sigma T\), where \(T\) combines the view
rotation and perspective Jacobian, the pullback to \(\Sigma\) is
\(T(\partial L/\partial C)T^\top\). Packing that result sums the two
off-diagonal entries. The dependence of \(T\) on the transformed position
also propagates the correction to 3D means. With scale/quaternion inputs,
the same covariance error flows through \(M\) to both scale and rotation,
so antialiasing can explain failures on those parameters even at unit
modifier. This argument does not assign every Stage 3 error to this defect.
CPU tests compare the corrected expression and the inherited expression
against float64 autograd on anisotropic covariances and check the clipped
case. A fixed-mask reference exercises all six 3D covariance components.

## Exact center and distributed discrepancies

For β=1 and an isolated centered pixel, displacing an axis by \(t\) produces
\(q=t^2 a\), with \(a>0\) the axis conic coefficient expressed in the
same coordinate units. The right and left kernel slopes at zero are
\(-\sqrt{a}/2\) and \(+\sqrt{a}/2\), respectively. The forward function
has a cusp. The CUDA convention assigns a zero spatial gradient at zero,
and the float64 reference checks that convention separately from the
one-sided slopes. The near-center CUDA derivative floor is still in force,
so within its positive-\(q\) range the exact-forward derivative can differ
from the deliberately bounded backward.

The historical report reader includes every `center/screen_ndc` row,
including `cusp_fail`. For a new run, the center-only check uses a
predeclared \(10^{-4}\) NDC step to reduce cancellation at the single
pixel. It compares the mean of the two one-sided slopes using independently
measured float32 pixel displacements. It still requires finite slopes of
opposite sign, a near-zero analytical gradient, agreement with the symmetric
estimate at the original tolerance, and stable sampled contribution masks.
The previous \(10^{-5}\) step remains in the sweep. This change does not
retroactively reclassify the four historical failures.

The focused diagnostic uses fixed steps
`5e-4, 1e-4, 5e-5, 1e-5, 2e-6`. Each row reports both one-sided slopes,
the central estimate, the actual float32 scalar perturbations or projected
NDC offsets, separate mask and tile changes, depth ordering, and SH clamp
state. The fixed-support float64 autograd reference freezes the observed
active set and order, using packed-covariance unpacking, the forward
projection epsilon, and the renderer's direct quaternion polynomial
without renormalizing perturbations. It differentiates RGB and inverse
depth independently. For a single primitive the screen shift uses
effective displacement as the denominator. For a joint shift the nominal
perturbation is used and per-primitive realized displacements are recorded.
The conservative per-case opacity and transmittance bounds verify that
alpha saturation and early termination cannot account for discrepancies
in these fixtures. Inspect the slope progression before assigning smaller
residuals to precision, an active-set jump, or a derivative defect.

The broad Stage 3 thresholds remain unchanged. The focused suite reports
its preassigned primary step separately from the other steps, and uses the
same thresholds. Its scale-modifier, antialiasing compensation, and exact-center
controls also require a primary fixed-support reference match. GPU data
are still required for the historical center rows and the remaining
distributed errors.

## Equivalence impact

The historical Stage 1 and Stage 2 passes describe their recorded
revisions. The new CUDA change is backward-only and shared by β=1, 2, 4.
Gaussian backward with antialiasing or a nonunit scale modifier now
intentionally differs from pristine upstream. The Stage 2 fixtures include
both settings, so its prior equivalence verdict must not be applied to the
new build. A rerun should distinguish these expected differences from any
unexpected deviations. The antialiasing-off, unit-modifier backward path
is algebraically preserved. The existing stages and the pristine checkout
remain available for reproducing the old behavior.

## V100 commands

```bash
cd /home/rizk_lab/shared/kiran/kernel-specialization-3d-splatting
git switch experiment5-controlled-kernels
git pull --ff-only origin experiment5-controlled-kernels
conda activate /home/rizk_lab/shared/kiran/envs/kernel_exp5
module load cuda/12.3
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export CUDAHOSTCXX="$CXX"
export TORCH_CUDA_ARCH_LIST=7.0

EXP=experiments/tpami_kernel_intervention
REL="$EXP/vendor/gaussian-splatting/submodules/diff-gaussian-rasterization"
RUN=$(mktemp -d "${TMPDIR:-/tmp}/exp5-stage3b.XXXXXXXX")
git archive HEAD "$REL" | tar -x -C "$RUN"
BUILD="$RUN/$REL"
(cd "$BUILD" && python setup.py build_ext --inplace)

python "$EXP/tests/gpu_stage3b_diagnostic.py" --rasterizer-dir "$BUILD" \
  --historical-report results/exp5_extended_gradients/run.VekY9W6m/extended_gradients.json \
  --output "$RUN/stage3b.json"
PYTHONPATH="$BUILD" bash "$EXP/scripts/run_gpu_smoke.sh"
PYTHONPATH="$BUILD" python "$EXP/tests/gpu_extended_gradient_validation.py" \
  --output "$RUN/extended_gradients.json"
```

Omit `--historical-report` if the old HPC report is unavailable. The
in-place build is isolated in the new run directory. The focused runner
checks the package and extension paths and records the loaded binary hash.
