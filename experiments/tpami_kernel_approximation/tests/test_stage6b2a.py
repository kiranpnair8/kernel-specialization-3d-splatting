import unittest
from unittest.mock import patch

from experiments.tpami_kernel_approximation import learned as ld
from experiments.tpami_kernel_approximation.evaluation_refinement import BASE_GRID, evaluate
from experiments.tpami_kernel_approximation.recover_stage6b2 import audit_selection, replay_candidate
from experiments.tpami_kernel_approximation.targets import development_targets


def frozen(target, beta, coefficients, source="synthetic"):
    # Prescribed narrow overlapping atoms, with no optimization or inner solve.
    centers = [-.21, -.195, -.181, -.168, -.15, -.132, -.118, -.10]
    fit = ld.fit_geometry(target, ld.pack(centers, [ld.MIN_WIDTH]*8), beta,
                          coefficients=coefficients)
    return dict(beta=beta, n_primitives=8, protocol="paired", source=source, method="reduced",
                termination="budget", **ld.assess(target, beta, fit))


class RefinementTests(unittest.TestCase):
    def test_frozen_interval_failures_localize_to_old_independent_grid(self):
        for target in (t for t in development_targets() if t.family == "interval"):
            for beta in (1, 2, 4):
                with self.subTest(target=target.name, beta=beta):
                    coefficients = [.25, 2, -2, 2, -2, 2, -2, 2, -2] if beta == 1 else [
                        .2, 2, 2, 2, 2, 0, 0, 0, 0]
                    original = frozen(target, beta, coefficients)
                    with patch.object(ld, "fit_geometry", side_effect=AssertionError("Refit called")):
                        row, panels = replay_candidate(target, original, True)
                    self.assertTrue(row["historical_replay_passed"])
                    self.assertTrue(row["adaptive_passed"])
                    self.assertFalse(row["refined_grid_sensitive"])
                    self.assertLess(row["max_probe_residual_float64_difference"], 1e-12)
                    self.assertEqual(row["coefficients"], coefficients)
                    self.assertTrue(any(p["target_breakpoint_endpoint"] for p in panels))
                    if beta == 1:
                        self.assertTrue(row["historical_grid_sensitive"])
                        self.assertEqual(row["diagnosis"], "historical_uniform_grid_underresolution")
                        self.assertGreater(row["refined_resolution"], 2*BASE_GRID)

    def test_first_grid_pair_cannot_pass_the_sensitive_fixture(self):
        target = next(t for t in development_targets() if t.name == "interval/half_width_0.03125")
        original = frozen(target, 1, [.25, 2, -2, 2, -2, 2, -2, 2, -2])
        row = evaluate(target, 1, original, max_grid=2*BASE_GRID)
        self.assertTrue(row["refined_grid_sensitive"])
        self.assertEqual(set(row["grid_levels"]), {"8192", "16384"})

    def test_recovered_candidate_can_replace_fallback(self):
        target = next(t for t in development_targets() if t.name == "interval/half_width_0.03125")
        failed = frozen(target, 1, [.25, 2, -2, 2, -2, 2, -2, 2, -2], "initially_rejected")
        fallback = frozen(target, 1, [1.9, 0, 0, 0, 0, 0, 0, 0, 0], "fallback")
        case = dict(target=target.name, beta=1, n_primitives=8, selected=fallback,
                    best_unfiltered_source="initially_rejected", best_unfiltered_grid_sensitive=True,
                    numerical_validation_passed=False, monotonicity_passed=True,
                    fixed_reference_check_passed=True, primary_optimization_limited=True,
                    empirical_classification="stationarity_unresolved", invalid_inner_evaluations=0)
        report = audit_selection(case, [replay_candidate(target, row, True)[0]
                                        for row in (failed, fallback)], [], None)
        self.assertTrue(report["selection_changed"])
        self.assertFalse(report["historical_numerical_validation_passed"])
        self.assertTrue(report["revised_numerical_validation_passed"])
        self.assertEqual(report["revised_selected_id"], "paired/initially_rejected/reduced")
        self.assertEqual(report["revised_empirical_classification"], "practical_optimization_uncertainty")


if __name__ == "__main__":
    unittest.main()
