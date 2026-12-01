import importlib.util
from pathlib import Path
import sys
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("PIL"), "Requires NumPy and Pillow")
class ControlledOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        sys.path.insert(0, scripts)
        cls.addClassCleanup(sys.path.remove, scripts)
        import compare_room_oracles as analysis
        import numpy as np
        cls.analysis, cls.np = analysis, np

    def test_pool_cardinality_and_matched_seeds(self):
        within, cross = self.analysis.pools()
        self.assertEqual(len(within), 3)
        self.assertEqual(len(cross), 27)
        self.assertEqual(sum(key.startswith("matched") for key in cross), 3)
        self.assertEqual(len(set(cross.values())), 27)
        for members in (*within.values(), *cross.values()):
            self.assertEqual(len(set(members)), 3)
        for key, members in cross.items():
            selected = [self.analysis.MODELS[i] for i in members]
            self.assertEqual({b for b, _ in selected}, {1, 2, 4})
            self.assertEqual(len({seed for _, seed in selected}) == 1, key.startswith("matched"))

    def test_weighted_min_and_tie_sensitivity(self):
        np = self.np
        cost = np.array([[[0.1, 0.100008, 0.3], [0.2, 0.15, 0.18]]])
        oracle, ties = self.analysis.pool_metrics(cost, np.array([[4, 1]]), (0, 1, 2))
        self.assertAlmostEqual(oracle, .11)
        self.assertEqual(ties, [(0., 0.), (.5, .8), (.5, .8)])

    def test_paired_contrast_and_common_gaussian_reference(self):
        np = self.np
        within, cross = self.analysis.pools()
        individual = np.ones((2, 9))
        individual[:, self.analysis.COMMON] = [0.5, .75]
        results = {key: np.array([.2, .4]) if key in cross else np.array([.3, .5])
                   for key in (within | cross)}
        summary, _, contrasts, per_view, _ = self.analysis.summarize(
            [{"name": "a"}, {"name": "b"}], individual, {32: results}, [300] * 9, np.array([[0, 0], [1, 1]]),
        )
        row = next(r for r in summary if r["pool"] == "matched_42_42_42")
        self.assertAlmostEqual(row["gain_vs_common_gaussian_pct"], 52.)
        self.assertEqual(row["best_individual"], "beta2_seed42")
        row = next(r for r in contrasts if r["cross"] == "mean_matched" and r["within"] == "within_beta2")
        self.assertAlmostEqual(row["mean"], -.1)
        self.assertAlmostEqual(row["ci_low"], -.1)
        self.assertEqual(len([r for r in per_view if r["cross"] == "mean_matched"]), 6)
