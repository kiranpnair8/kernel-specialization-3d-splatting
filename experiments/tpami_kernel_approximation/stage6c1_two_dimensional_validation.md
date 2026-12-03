# Stage 6C.1 — Two-dimensional approximation and validation

This stage establishes a CPU-only 2D numerical foundation. The Stage 6A and 6B outputs remain read-only. The benchmark uses a small, fixed set of numerical fixtures. It does not estimate structural ranking reversals.

## Isotropic model and derivatives

On the square \(\Omega=[-1,1]^2\), let \(d=x-\mu_i\), \(r=\|d\|_2\), and \(p_i=\log(2)(r/h_i)^\beta\). The atom is \(\phi_i=\exp(-p_i)\) for beta 1, 2 or 4. It has unit peak, half-maximum radius \(h_i\), and full support. The fitted field is \(b+\sum_i a_i\phi_i\). Each primitive contributes two center coordinates, one log half-width and one signed amplitude, for \(4N+1\) scalar model parameters including the intercept. Coordinates lie in [−1, 1], half-widths in [1/64, 1], and amplitudes and intercept in [−2, 2]. Validation and fitting use float64. The objective is the integral of squared error divided by four, the square's area.

Away from coincidence, the primitive's contribution has center derivative \(a_i\beta p_i\phi_i d/r^2\) and log-width derivative \(a_i\beta p_i\phi_i\). The amplitude derivative is \(\phi_i\), and the intercept derivative is one. The MSE gradient on frozen quadrature nodes is the weighted inner product of twice the residual with these derivatives. At coincidence use a symmetric zero spatial derivative. For beta 1, the one-sided center slopes differ. The smooth derivative tests exclude that cusp, and the cusp test checks both sides explicitly. Bounded fixtures use inward second-order differences, including a feasible direction spanning all parameter blocks. The tests concern derivatives at fixed quadrature nodes. They do not differentiate the node generator.

The infinite-plane mass is \(2\pi h_i^2 (\log 2)^{-2/\beta}\Gamma(2/\beta)/\beta\). Under unit-mass normalization the radial second moment is \(h_i^2 (\log 2)^{-2/\beta}\Gamma(4/\beta)/\Gamma(2/\beta)\); the second moment per axis is half. Independent radial quadrature verifies both. Kernel equivariance under joint rotations and translations does not imply equal captured mass on the finite square. The corner fixture verifies cropped squared mass by adaptive integration and, for beta 2, a product of two analytic error-function integrals. Evaluation on the square does not truncate or renormalize the profile.

### Future anisotropic convention

A half-maximum matrix \(H=R(\theta)\operatorname{diag}(h_1^2,h_2^2)R(\theta)^\top\) would replace \((r/h)^2\) with \(q=(x-\mu)^\top H^{-1}(x-\mu)\). The half-maximum ellipse is \(q=1\). This is a radius-matrix convention, with Gaussian covariance \(H/(2\log 2)\) for beta 2. For general beta, unit-mass covariance is \((\log 2)^{-2/\beta}\Gamma(4/\beta)H/[2\Gamma(2/\beta)]\). Two center coordinates, two log principal widths, one orientation and one amplitude give \(6N+1\) scalars including the intercept. A future implementation should address equivalent axis orderings and unidentified orientation when widths agree. Stage 6C.1 implements only the isotropic model.

## Developmental targets and integration

The target module generates sharp and cubic-smoothed oriented half-planes, cosine gratings, straight and curved strips, a heterogeneous field and a smooth polynomial. The normal coordinate is \(v\), the tangent coordinate is \(u\), and the curved strip uses \(|v-\kappa u^2|\) with an explicit threshold. Its width is measured in that level-set coordinate. It is not a constant Euclidean normal thickness along the curve. Rotation, translation, intensity levels, phase, frequency, transition, width and curvature are recorded for each fixture. The deterministic development seeds 0–63 and reserved confirmatory seeds 1000–1099 are disjoint. This benchmark realizes only development seeds 0–6.

Fitting uses an eight-node tensor Gauss rule on background panels of width at most 1/16. Sweep in one axis and subdivide the other at analytic contour crossings on each slice. Add sweep breaks where contours enter or leave the square, and where curved crossings coalesce. Also subdivide both axes at atom centers and at offsets of two half-widths. This resolves the target far from narrow primitives and limits integration error around cusps. Target-blind tensor Gauss is available for comparison. In the translated vertical step test its error was 1.47×10⁻³, while the split rule recovered the exact integral to float64 accuracy. The centered rotated step and smooth polynomial controls also have independent exact integrals.

Validation uses a transposed Gauss sweep with 12 nodes per panel and maximum panel width 1/24. Evaluate two independent shifted composite grids at nominal sizes 128 and 256 per axis. They use distinct interior nodes while respecting the same analytic contours. The empirical envelope is the maximum of fitting-to-refined disagreement, the largest shifted-grid-to-refined discrepancy and the spread among the shifted-grid estimates. Separate nested adaptive integrations check representative boundary-truncated atoms and exact target controls. A failed envelope remains a failed check. The 2D envelope target is 10⁻⁵ and the practical MSE margin remains 10⁻⁴. These checks do not give a uniform quadrature error certificate for arbitrary new geometries or target frequencies.

## Fixed dictionaries and local benchmark

The coefficient fit reuses the 1D rank-checked SVD and bounded BVLS/TRF machinery. It reports rank, singular values, solver calls, boxes and projected KKT error. An independent TRF call checks objective and KKT agreement. Constant targets have an exact intercept-only solution. The solver uses it while retaining dictionary diagnostics, since near-duplicate columns can introduce roundoff into the SVD coefficients. This preserves the exact-control criterion. Rank-deficient duplicate atoms, near-duplicate ill-conditioned designs, an active coefficient bound, signed cancellation, permutation and zero-amplitude budget nesting are covered.

The initial validation run caught a constant-fit roundoff residual of about 1.1×10⁻²⁶ in a nearly singular dictionary. Returning the known exact constant solution fixed that control without changing the tolerance. The verified run passed all 44 CPU tests and all 60 one-sided or centered/directional comparisons. Maximum absolute gradient discrepancy was 2.48×10⁻⁹. The four fit fixtures reached a maximum integration envelope of 4.12×10⁻⁶ and maximum independent solver MSE difference of 8.69×10⁻¹³. The narrow signed-cancellation checks and zero-atom nesting passed across beta. Their absolute errors describe these fixtures, with no high relative-accuracy claim for residuals near machine precision.

The local benchmark took about 6 s for validation, excluding figure export. The fitting grids had about 82,000–122,000 nodes, and the shifted/transposed checks reached roughly 512,000 samples in one grid. Median fitting-grid objective and gradient calls took about 4–36 ms and 5–61 ms, respectively. Coefficient solves took about 7–85 ms. Tracemalloc observed about 8–37 MB during gradient calls, and the largest evaluation grid alone used about 12.3 MB. Measurements include NumPy buffers tracked by tracemalloc. They exclude external allocations the tool cannot trace and are not process RSS. Each objective costs O(MN) in sample/atom work. Narrow widths, more geometry splits, and the product of independent grid resolutions can increase M considerably. The recorded timing and memory metrics are inputs to Stage 6C.2 planning.

## HPC reproduction

Use a CPU environment with NumPy, SciPy, Matplotlib and mpmath for the combined tests.

```bash
cd /home/rizk_lab/shared/kiran/kernel-specialization-3d-splatting
git switch experiment5-controlled-kernels
git pull --ff-only origin experiment5-controlled-kernels
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

python -m unittest discover -s experiments/tpami_kernel_approximation/tests -p 'test_*.py'
python -m experiments.tpami_kernel_approximation.run_stage6c1 \
  --output "results/experiment6/stage6c1-$(date +%Y%m%d-%H%M%S)"
```

The runner writes the machine-readable `stage6c1_validation.json`, fixture, derivative and benchmark CSVs, and target/kernel figures in PNG and PDF. The destination must be new. A failed numerical gate returns nonzero after writing the results.
