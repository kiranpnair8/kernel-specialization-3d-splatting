import unittest

import numpy as np

from experiments.tpami_kernel_approximation import learned as ld
from experiments.tpami_kernel_approximation.audit_stage6b_optimization import reliability
from experiments.tpami_kernel_approximation.run_stage6b2 import Settings, embed, run_case, verify_embedding
from experiments.tpami_kernel_approximation.targets import development_targets


class NestedBudgetTests(unittest.TestCase):
    def setUp(self):
        self.target = next(t for t in development_targets() if t.name == "step/sharp")

    def test_embedding_retains_intercept_atoms_and_predictions(self):
        earlier = dict(centers=[-.17, .38], half_widths=[.06, .33], coefficients=[.52, -.11, 2.])
        point, coef = embed(earlier, 4)
        centers, widths = ld.unpack(point)
        np.testing.assert_array_equal(centers[:2], earlier["centers"])
        np.testing.assert_allclose(widths[:2], earlier["half_widths"], rtol=1e-15)
        np.testing.assert_array_equal(coef, [.52, -.11, 2., 0., 0.])
        for beta in (1, 2, 4):
            self.assertTrue(verify_embedding(self.target, beta, earlier, point, coef)["embedding_passed"])

    def test_monotonicity_and_historical_incumbent_with_tiny_budget(self):
        settings = Settings(starts=4, evaluations=2, extended_evaluations=2, additional_starts=1)
        previous = None
        for count in (1, 2, 4, 8):
            historical = None if previous is None else previous.copy()
            if historical:
                point, coef = embed(previous, count)
                centers, widths = ld.unpack(point)
                historical.update(centers=centers.tolist(), half_widths=widths.tolist(),
                                  coefficients=coef.tolist(), optimization_limited=True)
            case, tables = run_case(self.target, 1, count, previous, historical, settings, diagnostics=False)
            self.assertTrue(case["monotonicity_passed"])
            self.assertTrue(case["fixed_reference_check_passed"])
            self.assertTrue(case["numerical_validation_passed"])
            self.assertTrue(all(row["evaluations"] <= 2 for row in tables["restarts"]))
            if previous:
                self.assertTrue(case["embedding"]["embedding_passed"])
                self.assertTrue(any(row["source"] == "stage6b1" for row in tables["restarts"]))
            previous = case["best"]

    def test_supplied_feasibility_is_independent_of_inner_stationarity(self):
        point = ld.pack([0.], [.1])
        row = ld.fit_geometry(self.target, point, 2, coefficients=[0., 0.])
        self.assertTrue(row["feasible"])
        self.assertFalse(row["inner_valid"])
        self.assertEqual(row["coefficient_solver_calls"], 0)
        self.assertFalse(ld.fit_geometry(self.target, point, 2, coefficients=[3., 0.])["feasible"])

    def test_empirical_classification_keeps_stopping_and_failures_distinct(self):
        row = dict(grid_sensitive=False, invalid_inner_evaluations=0, feasible=True,
                   projected_gradient=1e-8, termination="budget")
        self.assertEqual(reliability(row, [0.]), "budget_exhausted_negligible_observed_change")
        self.assertEqual(reliability(row, [None]), "diagnostics_unavailable")
        self.assertEqual(reliability(row, [.001]), "practical_optimization_uncertainty")
        self.assertEqual(reliability(row | {"grid_sensitive": True}, [0.]), "numerically_unresolved")


if __name__ == "__main__":
    unittest.main()
