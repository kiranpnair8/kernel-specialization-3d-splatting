import unittest

import numpy as np

from experiments.tpami_kernel_approximation import learned as ld
from experiments.tpami_kernel_approximation.run_stage6b2b import (
    banks, classification, extend_interval, keep, evaluate_fit, stationarity_check,
)
from experiments.tpami_kernel_approximation.targets import development_targets


class TargetedReliabilityTests(unittest.TestCase):
    def test_priority_banks_are_paired_independent_and_bounded(self):
        first = banks("texture/cycles_16", 4)
        second = banks("texture/cycles_16", 4)
        self.assertEqual([len(p[1]) for p in first], [32, 32, 8, 8, 1, 1])
        labels = {label for _, starts, _ in first[:4] for label, _ in starts}
        self.assertEqual(len(labels), 80)
        for (_, starts, _), (_, repeat, _) in zip(first, second):
            for (label, x), (other, y) in zip(starts, repeat):
                self.assertEqual(label, other)
                np.testing.assert_array_equal(x, y)
                for value, (lower, upper) in zip(x, ld.bounds(4)):
                    self.assertLessEqual(lower, value)
                    self.assertLessEqual(value, upper)
        np.testing.assert_array_equal(first[2][1][0][1], first[4][1][0][1])

    def test_feasible_incumbent_survives_invalid_trial(self):
        saved = {"validated": True, "integrated_mse": .01, "projected_gradient": 1e-8}
        self.assertIs(keep(saved, {"validated": False, "integrated_mse": .0001}), saved)
        self.assertIs(keep(saved, {"validated": True, "integrated_mse": .02}), saved)
        self.assertEqual(classification(saved, False, [0], True),
                         "budget_exhausted_negligible_observed_change")
        self.assertEqual(classification(saved, False, [2e-4], False),
                         "practical_optimization_uncertainty")

    def test_interval_n16_exact_embedding_and_fixed_checks(self):
        target = next(t for t in development_targets() if t.name == "interval/half_width_0.125")
        point = ld.pack(np.linspace(-.9, .9, 8), [.17]*8)
        old = evaluate_fit(target, 1, ld.fit_geometry(target, point, 1), "recovered", "test", "supplied")
        fixed = {(target.name, 1, 16, r): r/100 for r in (.5, 1., 2.)}
        selected, rows, _, _, check, references = extend_interval(target, 1, old, fixed, True, 2)
        self.assertTrue(check["embedding_passed"])
        self.assertTrue(check["monotonicity_passed"])
        self.assertTrue(check["fixed_reference_check_passed"])
        self.assertEqual(len(selected["centers"]), 16)
        self.assertEqual(len(references), 3)
        self.assertEqual([r["stage6a_unbounded_mse"] for r in references], [.005, .01, .02])
        self.assertTrue(all(row["evaluations"] <= 2 for row in rows))

    def test_stationarity_and_mse_are_separate(self):
        target = next(t for t in development_targets() if t.name == "texture/cycles_8")
        point = ld.pack([-.3, .2], [.19, .12])
        fit = ld.fit_geometry(target, point, 2, coefficients=[.5, .01, .02])
        old = evaluate_fit(target, 2, fit, "recovered", "test", "supplied")
        result, check = stationarity_check(target, 2, old, 5)
        self.assertGreater(check["before_coefficient_kkt"], ld.KKT_TOL)
        self.assertLess(check["after_coefficient_kkt"], ld.KKT_TOL)
        self.assertEqual(check["polished_mse_gain"], old["integrated_mse"]-result["integrated_mse"])


if __name__ == "__main__":
    unittest.main()
