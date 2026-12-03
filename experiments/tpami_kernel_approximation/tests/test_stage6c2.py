import unittest

import numpy as np

from experiments.tpami_kernel_approximation import learned2d as l
from experiments.tpami_kernel_approximation.run_stage6c2 import battery, fitting_grid, select, verify
from experiments.tpami_kernel_approximation.quadrature2d import build_grid


class Learned2DTests(unittest.TestCase):
    def test_full_design_and_paired_initialization_banks(self):
        fields = battery()
        self.assertEqual(len(fields)*3*3, 81)
        self.assertEqual(len(fields)*3*sum(len(l.starts(n)) for n in (2, 4, 8)), 648)
        for n in (2, 4, 8):
            for (label, seed, point), (other, seed2, repeat) in zip(l.starts(n), l.starts(n)):
                self.assertEqual((label, seed), (other, seed2))
                np.testing.assert_array_equal(point, repeat)
                self.assertTrue(all(lo <= x <= hi for x, (lo, hi) in zip(point, l.bounds(n))))

    def test_nuisance_controls_across_structural_levels(self):
        t = battery()
        for left, right in (("sharp", "smooth"), ("thin_strip", "wide_strip"), ("texture_2", "texture_16")):
            for attr in ("orientation", "translation", "phase", "foreground", "background", "seed"):
                self.assertEqual(getattr(t[left], attr), getattr(t[right], attr))

    def test_optimizer_keeps_incumbent_at_hard_ceiling(self):
        target = battery()["sharp"]
        grid = build_grid(target, order=4, max_panel=.25)
        before = grid.points.copy()
        obj = l.Reduced(target, grid, 2)
        best, first, reported = l.optimize(obj, l.starts(2)[0][2], 2)
        self.assertEqual(reported["evaluations"], 2)
        self.assertTrue(best["inner_valid"])
        self.assertLessEqual(best["loss"], first["loss"])
        np.testing.assert_array_equal(before, grid.points)

    def test_zero_amplitude_embedding_preserves_bounded_model_and_mse(self):
        target = battery()["sharp"]
        grid = fitting_grid(target)
        point = l.starts(2)[0][2]
        cost = l.Reduced(target, grid, 2).evaluate(point)
        saved = l.assess_fit(target, grid, 2, cost)
        embed, coeff = l.embed(saved, 4)
        np.testing.assert_array_equal(coeff[-2:], [0., 0.])
        _, check = l.verify_embedding(target, grid, 2, saved, embed, coeff)
        self.assertTrue(check["passed"])

    def test_invalid_superior_candidate_not_promoted(self):
        a = {"independent_gauss_mse": .01, "numerical_valid": True}
        b = {"independent_gauss_mse": .001, "numerical_valid": False}
        self.assertIs(select([a, b]), a)

    def test_reduced_gradient_with_active_coefficients(self):
        checks = verify()["reduced_gradient_checks"]
        self.assertEqual(len(checks), 42)
        self.assertTrue(all(r["passed"] for r in checks))
        for beta in (1, 2, 4):
            self.assertTrue(any(r["active_coefficients"] and r["beta"] == beta for r in checks))


if __name__ == "__main__":
    unittest.main()
