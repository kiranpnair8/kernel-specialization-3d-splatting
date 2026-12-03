import math
import unittest

import numpy as np

from experiments.tpami_kernel_approximation import spatial2d as model
from experiments.tpami_kernel_approximation.numerics import BETAS
from experiments.tpami_kernel_approximation.quadrature2d import build_grid
from experiments.tpami_kernel_approximation.run_stage6c1 import derivative_checks, symmetry_checks
from experiments.tpami_kernel_approximation.targets2d import Target2D, fixtures, realize


class Spatial2DTests(unittest.TestCase):
    def test_profiles_peak_half_width_and_radial_symmetry(self):
        for beta in BETAS:
            points = [[0, 0], [.21, 0], [0, -.21], [.21/math.sqrt(2)]*2]
            result = model.basis(points, [[0, 0]], [.21], beta)[:, 1]
            np.testing.assert_allclose(result, [1., .5, .5, .5], atol=1e-14)

    def test_spatial_derivative_and_equivariance(self):
        self.assertTrue(all(r["passed"] for r in derivative_checks()))
        self.assertTrue(all(r["passed"] for r in symmetry_checks()))

    def test_rotated_jump_and_strip_area(self):
        for theta in (0., math.pi/2, .6):
            sharp = Target2D("sharp", orientation=theta, background=0., foreground=1.)
            grid = build_grid(sharp, order=4)
            self.assertAlmostEqual(float(grid.weights.sum()), 1.)
            self.assertAlmostEqual(float(grid.weights @ sharp.evaluate(grid.points)), .5, places=13)
        strip = Target2D("strip", orientation=0, structure_width=.25, background=0., foreground=1.)
        self.assertAlmostEqual(float((g := build_grid(strip, order=4)).weights @ strip.evaluate(g.points)), .125)

    def test_curved_slice_roots_match_contour_values(self):
        t = Target2D("curved", orientation=.58, curvature=.8, structure_width=.06)
        normal, tangent, origin = t.frame()
        roots = t.slice_roots(.4)
        self.assertTrue(roots)
        for y in roots:
            d = np.array([.4, y])-origin
            value = d @ normal-.8*(d @ tangent)**2
            self.assertAlmostEqual(abs(value), .03, places=11)

    def test_deterministic_targets_and_seed_partition(self):
        a, b = realize("heterogeneous", 8), realize("heterogeneous", 8)
        self.assertEqual(a, b)
        with self.assertRaises(ValueError):
            realize("texture", 8, bank="confirmatory")
        points = np.random.default_rng(91).uniform(-1, 1, (1000, 2))
        for target in fixtures():
            self.assertTrue(np.all((target.evaluate(points) >= 0) & (target.evaluate(points) <= 1)))
        dark = Target2D("sharp", foreground=.2, background=.8)
        np.testing.assert_allclose(dark.evaluate([[-1., 0.], [1., 0.]]), [.8, .2])

    def test_duplicate_and_bounded_solver_cases(self):
        target = Target2D("polynomial", foreground=.49, background=.49)
        grid = build_grid(target, order=3, max_panel=.25)
        exact = model.fit_linear(grid, target, [[.22, -.18]]*2, [.24]*2, 4)
        self.assertTrue(exact["inner_valid"])
        self.assertEqual(exact["rank"], 2)
        self.assertLess(exact["mse"], 1e-26)
        self.assertEqual(exact["parameter_count"], 9)
        centers = [[.01, .08], [.013, .08]]
        widths = [.18, .18]

        class NearbyDifference:
            def evaluate(self, points):
                return model.basis(points, centers, widths, 2) @ [.5, -3, 3]

        bounded = model.fit_linear(grid, NearbyDifference(), centers, widths, 2)
        self.assertTrue(bounded["feasible"] and bounded["inner_valid"])
        self.assertLess(bounded["kkt"], 1e-9)
        self.assertAlmostEqual(max(abs(bounded["coefficients"][1:])), 2.)

    def test_zero_atom_padding_preserves_frozen_prediction(self):
        points = [[.03, -.4], [0., 0.], [.2, .5]]
        for beta in BETAS:
            values = model.predict(points, [[0, 0]], [.1], beta, [.3, -.7])
            padded = model.predict(points, [[0, 0], [-.2, 1.]], [.1, .2], beta, [.3, -.7, 0.])
            np.testing.assert_allclose(padded, values, atol=1e-15)


if __name__ == "__main__":
    unittest.main()
