import unittest

import numpy as np

from experiments.tpami_kernel_approximation import learned as ld
from experiments.tpami_kernel_approximation.diagnose_stage6b_quadrature import FROZEN, replay, target_for_replay
from experiments.tpami_kernel_approximation.targets import development_targets
from experiments.tpami_kernel_approximation.verify_stage6b import derivative_checks


class QuadratureTests(unittest.TestCase):
    def test_four_frozen_regressions(self):
        target = target_for_replay()
        for fixture in FROZEN:
            with self.subTest(fixture=fixture.name):
                sweep, report = replay(target, fixture)
                self.assertTrue(report["pass_reproduced"])
                self.assertTrue(report["pass_isolated"])
                self.assertTrue(report["pass_corrected"])
                old = next(row for row in sweep if row["rule"] == "historical_panels"
                           and row["resolution"] == 32)
                self.assertLess(old["coefficient_normal_residual"], 1e-12)

    def test_fitting_mesh_resolves_highest_target_frequency_and_center(self):
        points = ld.pack([-.42, .125], [ld.MIN_WIDTH] * 2)
        target = target_for_replay()
        x, w = ld.fitting_quadrature(target, points)
        self.assertNotIn(.125, x)
        self.assertNotIn(-.42, x)
        self.assertAlmostEqual(w.sum(), 2)
        self.assertAlmostEqual(w @ (target.evaluate(x)-.5)**2 / 2, .045, places=14)
        for beta in (1, 2, 4):
            with self.subTest(beta=beta):
                fitted = ld.fit_geometry(target, points, beta)
                self.assertFalse(ld.assess(target, beta, fitted)["grid_sensitive"])

    def test_high_frequency_central_differences_cross_common_mesh_knot(self):
        targets = {t.name: t for t in development_targets()}
        checks = [r for r in derivative_checks(targets) if r["target"] == "texture/cycles_16"]
        self.assertEqual(len(checks), 12)
        self.assertTrue(all(row["status"] == "passed" for row in checks))


if __name__ == "__main__":
    unittest.main()
