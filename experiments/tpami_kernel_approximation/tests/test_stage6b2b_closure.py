import json
import unittest
from unittest.mock import patch

import numpy as np

from experiments.tpami_kernel_approximation import close_stage6b2b as closure
from experiments.tpami_kernel_approximation import learned as ld
from experiments.tpami_kernel_approximation.evaluation_refinement import OLD_FIELDS
from experiments.tpami_kernel_approximation.targets import development_targets


class ClosureTests(unittest.TestCase):
    target = next(t for t in development_targets() if t.name == closure.FOCUS[0])

    def fixture(self):
        jump = self.target.breakpoints[0]
        centers = [jump, jump, float(np.nextafter(jump, 1.)), -.1, .37, .81]
        widths = [.019, .019, .021, .035, .016, .021]
        coefficients = [.49, 1.9, -1.87, .02, -.27, .19, -.12]
        fit = ld.fit_geometry(self.target, ld.pack(centers, widths), 1, coefficients=coefficients)
        row = ld.assess(self.target, 1, fit)
        return row | dict(beta=1, candidate_id="synthetic_frozen", validated=False, adaptive_passed=False,
                          historical_estimates={k: row[k] for k in OLD_FIELDS},
                          historical_grid_sensitive=row["grid_sensitive"])

    def test_analytic_constant_when_coincident_atoms_cancel(self):
        row = dict(centers=[.25, .25], half_widths=[.025, .025], coefficients=[.5, 2, -2])
        edges, repeats, near = closure.breakpoints(self.target, row)
        self.assertEqual(repeats, [{"point": .25, "occurrences": 2}])
        self.assertFalse(near)
        value, _ = closure.analytic_panels(self.target, row, edges, 60)
        self.assertAlmostEqual(float(value), .09, places=14)

    def test_nearly_coincident_panels_preserved_and_bounded(self):
        row = self.fixture()
        edges, repeats, near = closure.breakpoints(self.target, row)
        self.assertEqual(repeats[0]["occurrences"], 3)  # target jump plus two centers
        self.assertTrue(near[0]["tiny_panel_bound_used"])
        self.assertTrue(near[0]["float_midpoint_collapsed"])
        analytic, _ = closure.analytic_panels(self.target, row, edges, 100)
        value, error, panels = closure.adaptive_piecewise(self.target, row, edges)
        self.assertTrue(any(p["near_panel_bounded"] for p in panels))
        self.assertLess(error, 1e-10)
        self.assertAlmostEqual(value, float(analytic), places=13)

    def test_high_legacy_error_estimate_does_not_override_independent_agreement(self):
        row = self.fixture()
        real_legacy = closure.adaptive_legacy

        def flagged(*args):
            return real_legacy(*args) | {"error_estimate": 2.69e-7, "warnings": ["synthetic diagnostic warning"]}

        with patch.object(closure, "adaptive_legacy", side_effect=flagged), patch.object(
                ld, "fit_geometry", side_effect=AssertionError("Refit called")):
            result = closure.investigate(self.target, row)
        self.assertFalse(result["original_validated"])
        self.assertTrue(result["revised_validated"])
        self.assertGreater(result["legacy_adaptive"]["error_estimate"], ld.GRID_TOL)
        json.dumps(result, allow_nan=False)

    def test_real_quadpack_stress_case_with_tiny_panel(self):
        jump = self.target.breakpoints[0]
        near = float(np.nextafter(np.nextafter(jump, -1.), -1.))
        row = dict(centers=[-.28]*14+[jump, near], half_widths=[ld.MIN_WIDTH]*16,
                   coefficients=[.45]+[.01]*14+[-.8, .8])
        edges, _, _ = closure.breakpoints(self.target, row)
        legacy = closure.adaptive_legacy(self.target, row, edges)
        piece, error, panels = closure.adaptive_piecewise(self.target, row, edges)
        exact, _ = closure.analytic_panels(self.target, row, edges, 100)
        self.assertLess(abs(piece-float(exact)), 1e-12)
        self.assertLess(abs(legacy["mse"]-piece), 1e-11)
        self.assertLess(error, 1e-10)
        # QUADPACK versions can differ in whether this panel stops the
        # global integration. If it does, verify its priority and warning.
        if legacy["error_estimate"] > ld.GRID_TOL:
            self.assertTrue(legacy["warnings"])
            self.assertIn({"left": near, "right": jump}, legacy["initially_inflated_panels"])
        self.assertTrue(any(p["near_panel_bounded"] for p in panels))

    def test_safe_exclusion_keeps_unresolved_candidate_distinct(self):
        candidate = dict(analytic_mse_100_digits=.000134676866, corroborated_estimate=True,
                         revised_validated=False)
        winner = dict(analytic_mse_100_digits=.000118440513, revised_validated=True)
        decision = closure.exclusion(candidate, winner)
        self.assertTrue(decision["safely_dominated"])
        self.assertTrue(decision["unresolved_candidate_search"])
        self.assertFalse(closure.exclusion(candidate | {"corroborated_estimate": False}, winner)["safely_dominated"])
        self.assertFalse(closure.exclusion(candidate | {"analytic_mse_100_digits": .00011845}, winner)["safely_dominated"])


if __name__ == "__main__":
    unittest.main()
