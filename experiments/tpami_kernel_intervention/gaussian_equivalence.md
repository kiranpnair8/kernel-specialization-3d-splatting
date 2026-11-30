# Stage 2 — Gaussian baseline numerical equivalence

The suite compares the pinned upstream 3DGS rasterizer against Experiment 5
with `kernel_beta=2`. It exercises the public rasterizer API directly on
shared synthetic inputs. It does not load models or datasets.

## Source audit

The project's [upstream 3DGS pin](https://github.com/graphdeco-inria/gaussian-splatting/tree/54c035f7834b564019656c3e3fcc3646292f727d/submodules)
`54c035f7834b564019656c3e3fcc3646292f727d` points to
[rasterizer 9c5c202](https://github.com/graphdeco-inria/diff-gaussian-rasterization/tree/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0).
That rasterizer pins GLM at `5c46b9c07008ae65cb81ab79cd677ecc1934b903`.
All 20 tracked upstream rasterizer blobs and all 1,529 GLM blobs matched
the corresponding files in the pre-intervention project snapshot `4e7b753`.
This establishes source lineage for the renderer. It does not identify
the binary installed in any older Conda environment or audit HPC-only edits.

| Area | Original and controlled beta 2 |
| --- | --- |
| Python and C++ entry points | Same RGB, radii and inverse-depth outputs and the same gradient slots. The controlled settings and pybind calls carry an extra fixed `kernel_beta` argument in both directions. |
| Gaussian forward | The historical exponent and `exp` moved into the shared radial helper. Beta 2 keeps the original arithmetic expression and positive-power rejection. |
| Gaussian backward | The beta-2 branch retains Gaussian gradient expressions and the same conic packing and atomic accumulation. Moving expressions inside the beta dispatch may affect compiler optimization, including register use or floating-point instruction scheduling. |
| Support and covariance | Beta 2 keeps the rounded 3σ bound based on the projected covariance eigenvalue estimate and the same tile rectangle. Projection, the covariance floor of 0.3, optional precomputed covariance, scale/quaternion construction, and covariance backpropagation are shared. |
| Compositing and inverse depth | Depth sorting, capped alpha, the `1/255` cutoff, early transmittance termination and the weighted inverse-depth accumulation are shared. Hard boundaries can amplify otherwise small numerical differences. |
| Antialiasing | Both retain the same determinant-based opacity correction when enabled. Every fixture is run with the setting both off and on. |
| Gradient memory layout | Upstream materializes RGB but reads inverse-depth gradient storage as dense without checking strides. The controlled binding materializes both and validates their layouts. Both workers pass explicit contiguous gradients, including dense zeros for the unused output. |

The report records hashes for the files used from each checkout and lists
which Python and C/CUDA source files differ. A numerical discrepancy should
be examined alongside the source audit, compiler logs and repeated-run
variation. The suite does not establish equivalence of training trajectories.

## Coverage and tolerances

The driver saves one `inputs.pt` with a fixed CPU seed (502) and supplies that
same file to both worker processes. Four cases cover single-splat and
multi-splat inputs, including a behind-camera splat in each multi-splat
case. They exercise overlap, distinct opacities and depths, anisotropy, two non-square cameras,
both covariance paths and both appearance paths. Antialiasing doubles these
to eight fixtures. Each worker runs RGB-only, depth-only and combined vector
products with deterministic signed upstream gradients. All components of
each applicable input gradient are compared, including the screen-space
gradient returned for the renderer's placeholder input. Cases use the same
Python, PyTorch, compiler environment and GPU for both builds.

Exact equality is required for radii and the `radii > 0` visibility mask.
Floating-point comparisons use
`abs(controlled - original) <= atol + rtol * abs(original)`, with
`atol=2e-7, rtol=2e-6` for forward and `atol=2e-5, rtol=2e-5` for backward.
The forward budget allows a small number of float32 rounding steps at unit
scale. The larger backward budget anticipates accumulation across many
pixels and cancellation near zero. These are fixed acceptance thresholds
chosen before running Stage 2. Each independent forward/backward repeat
is compared with its counterpart and, within each renderer, with the first
repeat. Repeat variation is reported without adjusting the thresholds.
The default is three repeats. The JSON contains shape, dtype, finite checks,
maximum and mean absolute error, RMSE, and relative L2 error. Relative error
is undefined for a zero reference and appears as `null`.

## Run on a V100

```bash
cd /home/rizk_lab/shared/kiran/kernel-specialization-3d-splatting
git switch experiment5-controlled-kernels
git pull --ff-only origin experiment5-controlled-kernels
conda activate /home/rizk_lab/shared/kiran/envs/kernel_exp5
module load cuda/12.3
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export CUDAHOSTCXX="$CXX"

EXP=experiments/tpami_kernel_intervention
RUN=$(mktemp -d "${TMPDIR:-/tmp}/exp5-equivalence.XXXXXXXX")
python "$EXP/tests/gaussian_equivalence.py" \
  --original "$PWD/external/gaussian-splatting" \
  --output "$RUN/comparison"
```

Use the compiler settings from the validated Experiment 5 build if they differ
from the example. The driver verifies the original 3DGS, rasterizer and GLM
revisions and rejects tracked changes. When the external checkout is absent,
patched or at another revision, prepare a pristine reference in a new directory:

```bash
git clone https://github.com/graphdeco-inria/gaussian-splatting.git "$RUN/pristine-3dgs"
git -C "$RUN/pristine-3dgs" checkout --detach 54c035f7834b564019656c3e3fcc3646292f727d
git -C "$RUN/pristine-3dgs" submodule update --init --recursive -- submodules/diff-gaussian-rasterization
python "$EXP/tests/gaussian_equivalence.py" \
  --original "$RUN/pristine-3dgs" \
  --output "$RUN/pristine-comparison"
```

Both builds use only tracked sources copied to fresh output directories with
`TORCH_CUDA_ARCH_LIST=7.0`. Each worker runs in a separate isolated Python
process and validates the resolved package and extension paths. Nothing is
installed into either Conda environment. Inspect `equivalence_report.json`,
the build and worker logs, and the terminal summary. The report records
the actual project and upstream revisions, Python and Conda, package and
binary paths, binary hashes, PyTorch, CUDA toolkit/runtime and GPU details.
Use a fresh output directory for a rerun.

Stage 1 GPU results were reported on Tesla V100 for commit `1448ad4`.
Stage 2's source audit and CPU tests ran locally. The Stage 2 V100 build
and equivalence verdict are pending.
