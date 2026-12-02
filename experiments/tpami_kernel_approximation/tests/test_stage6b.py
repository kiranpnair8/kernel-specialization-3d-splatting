import unittest

import numpy as np

from experiments.tpami_kernel_approximation import learned as ld
from experiments.tpami_kernel_approximation.numerics import BETAS
from experiments.tpami_kernel_approximation.run_stage6b import practical_reversal, run_case
from experiments.tpami_kernel_approximation.targets import development_targets
from experiments.tpami_kernel_approximation.verify_stage6b import derivative_checks


class LearnedTests(unittest.TestCase):
    targets = {t.name: t for t in development_targets()}

    def test_admissible_lattices_and_paired_banks(self):
        for count, expected in ((1, 1), (2, 2), (4, 3), (8, 3)):
            bank, audit = ld.starts(count)
            self.assertEqual(len(bank), 4)
            self.assertEqual(sum(r["admissible"] for r in audit), expected)
            self.assertEqual(sum(name.startswith("lattice") for name, _ in bank), expected)
            for (_, first), (_, second) in zip(bank, ld.starts(count)[0]):
                np.testing.assert_array_equal(first, second)
                for value, (lower, upper) in zip(first, ld.bounds(count)):
                    self.assertLessEqual(lower, value)
                    self.assertLessEqual(value, upper)

    def test_envelope_derivatives_and_active_coefficient_bound(self):
        rows = derivative_checks(self.targets)
        for beta in BETAS:
            subset = [row for row in rows if row["beta"] == beta]
            self.assertTrue(any(r["active_bounds"] and r["status"] == "passed" for r in subset))
            self.assertTrue(any(not r["active_bounds"] and r["status"] == "passed" for r in subset))
            self.assertFalse(any(r["status"] == "failed" for r in subset))

    def test_cusp_center_uses_symmetric_subgradient(self):
        x = np.array([0.0])
        matrix, dc, dh = ld.basis(x, ld.pack([0.0], [0.5]), 1, derivative=True)
        np.testing.assert_array_equal(matrix, [[1, 1]])
        np.testing.assert_array_equal(dc, [[0]])
        np.testing.assert_array_equal(dh, [[0]])

    def test_bound_and_early_stop_preserve_incumbent(self):
        target = self.targets["step/sharp"]
        start = ld.pack([-.31, -.30], [.8, .8])
        result = ld.optimize(target, 2, start, evaluations=2)
        self.assertLessEqual(result["evaluations"], 2)
        self.assertLessEqual(result["best"]["loss"], result["initial"]["loss"])
        self.assertTrue(result["best"]["inner_valid"])
        self.assertLessEqual(np.abs(result["best"]["coefficients"]).max(), ld.CAP + 1e-10)

    def test_four_starts_retain_all_feasible_fixed_references(self):
        target = self.targets["texture/cycles_8"]
        bank, _ = ld.starts(2)
        rows, best, fixed = run_case(target, 2, 4, bank, 8, ld.CAP, "test")
        self.assertEqual(len(rows), 4)
        self.assertEqual(len(fixed), 2)
        self.assertTrue(best["fixed_reference_check_passed"])
        self.assertTrue(all(row["inner_kkt"] <= ld.KKT_TOL for row in rows))

    def test_spacing_ratios_undefined_with_one_active_atom(self):
        target = self.targets["polynomial/quadratic"]
        point = ld.pack([.04], [.35])
        row = ld.assess(target, 4, ld.fit_geometry(target, point, 4))
        self.assertEqual(row["width_to_nearest_active_spacing"], [None])
        self.assertIsNone(row["active_half_width_to_wavelength"])
        self.assertIsNone(row["feature_width_to_active_half_width"])

    def test_practical_reversal_requires_margin_on_both_targets(self):
        self.assertTrue(practical_reversal(-.0002, .0003))
        self.assertFalse(practical_reversal(-.00009, .0003))
        self.assertFalse(practical_reversal(.0002, .0003))


if __name__ == "__main__":
    unittest.main()
