import json
import unittest

import numpy as np

from experiments.tpami_kernel_approximation import analytical, normalization, pilot
from experiments.tpami_kernel_approximation.numerics import BETAS, gauss, midpoint_grid
from experiments.tpami_kernel_approximation.targets import development_targets


class AnalyticalTests(unittest.TestCase):
    def test_residual_resolves_error_below_float64_subtraction_limit(self):
        stable, _ = analytical.residual_projection(4, "constant", 0.0001, 64)
        reference = float(analytical.reference_projection(4, "constant", 0.0001, 80))
        self.assertLess(stable, 1e-30)
        self.assertAlmostEqual(stable / reference, 1, places=12)

    def test_local_ranking_reverses(self):
        for target, winner in (("constant", 4), ("cusp", 1)):
            errors = {b: analytical.residual_projection(b, target, 0.002, 64)[0] for b in BETAS}
            self.assertEqual(min(errors, key=errors.get), winner)

    def test_normalizations(self):
        rows = normalization.verify()
        self.assertTrue(all(r["passed"] for r in rows))
        for row in rows:
            achieved = row[f"{row['convention']}_width"]
            self.assertAlmostEqual(achieved, row["requested_width"])


class PilotTests(unittest.TestCase):
    def test_quadratures_respect_discontinuities(self):
        for quadrature in (gauss((-1, 0.13, 1), 10), midpoint_grid((-1, 0.13, 1), 200, 0.13)):
            x, weights = quadrature
            self.assertNotIn(0.13, x)
            self.assertAlmostEqual(weights @ (x > 0.13), 0.87, places=14)

    def test_constant_ties_with_intercept(self):
        constant = development_targets()[0]
        fits = [pilot.score_case(constant, 16, 2.0, b)[0] for b in BETAS]
        self.assertTrue(all(r["integrated_mse"] < 1e-26 for r in fits))
        gaps, rankings = pilot.comparisons(fits)
        self.assertEqual(rankings["numerically_undefeated_betas"], list(BETAS))
        self.assertTrue(all(r["comparison_status"] == "unresolved" for r in gaps))
        json.dumps([fits, gaps, rankings], allow_nan=False)

    def test_narrow_and_bounded_checks(self):
        target = next(t for t in development_targets() if t.name == "step/sharp")
        row, _ = pilot.score_case(target, 16, 0.5, 1)
        self.assertEqual(row["half_maximum_width"], 0.0625)
        self.assertTrue(row["integration_ok"] and row["solver_ok"])
        self.assertGreater(row["region_mse"], 0)
        _, bounded = pilot.score_case(target, 16, 2.0, 4)
        self.assertTrue(bounded["passed"])

    def test_ill_conditioned_bounded_case_meets_kkt_conditions(self):
        target = next(t for t in development_targets() if t.name == "step/sharp")
        _, bounded = pilot.score_case(target, 8, 2.0, 2)
        self.assertTrue(bounded["passed"])
        self.assertLess(bounded["kkt_violation"], 1e-9)
        self.assertGreater(bounded["n_bound_active"], 0)

    def test_one_atom_uses_length_as_reference_spacing(self):
        centers, half_width = pilot.geometry(1, 0.5)
        np.testing.assert_array_equal(centers, [0.0])
        self.assertEqual(half_width, 1.0)


if __name__ == "__main__":
    unittest.main()
