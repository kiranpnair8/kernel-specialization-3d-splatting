import unittest

from experiments.tpami_kernel_approximation.analyze_stage6b3 import (
    EXPECTED, PRACTICAL, STABLE, gap, paired, reversals,
)


def fit(name, beta, n, mse, classification=STABLE):
    return dict(target=name, beta=beta, n_primitives=n, integrated_mse=mse, numerical_envelope=1e-8,
                optimization_classification=classification, empirically_stable=classification == STABLE,
                optimization_sensitive=classification == PRACTICAL, optimization_unchecked=False)


class Stage6B3Tests(unittest.TestCase):
    def test_numerical_and_practical_thresholds_are_distinct(self):
        self.assertEqual(gap(.01, .01+1e-8, 1e-8, 1e-8)["status"], "numerically_unresolved")
        self.assertEqual(gap(.01, .01001, 1e-8, 1e-8)["status"], "within_practical_margin")
        self.assertEqual(gap(.01, .0101, 1e-8, 1e-8)["status"], "margin_boundary_unresolved")
        self.assertEqual(gap(.01, .0102, 1e-8, 1e-8)["practical_direction"], -1)

    def test_opt_limited_reversal_remains_in_best_found_only(self):
        rows = [fit("polynomial/quadratic", 1, 2, .01), fit("polynomial/quadratic", 2, 2, .02),
                fit("polynomial/quadratic", 4, 2, .02), fit("step/sharp", 1, 2, .02, PRACTICAL),
                fit("step/sharp", 2, 2, .01), fit("step/sharp", 4, 2, .03)]
        result = next(r for r in reversals(paired(rows)) if r["target_a"] == "polynomial/quadratic"
                      and r["n_primitives"] == 2 and r["left_beta"] == 1 and r["right_beta"] == 2)
        self.assertTrue(result["practical_reversal"])
        self.assertTrue(result["practical_optimization_sensitive"])
        self.assertFalse(result["stable_only"])

    def test_unique_coverage_and_no_interpolation(self):
        rows = [fit(name, beta, n, .02-beta/10000) for name, beta, n in sorted(EXPECTED)]
        pairs = paired(rows)
        contrasts = reversals(pairs)
        self.assertEqual(len(pairs), 102)
        self.assertEqual(len(contrasts), 75)
        self.assertEqual(sum(r["covered"] for r in contrasts), 63)
        self.assertTrue(all(r["practical_reversal"] is None for r in contrasts if not r["covered"]))


if __name__ == "__main__":
    unittest.main()
