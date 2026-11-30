import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires CPU PyTorch")
class GaussianEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The two scripts normally run by path. Make that directory visible
        # when tests are collected from the project root.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        cls.addClassCleanup(sys.path.pop, 0)
        import gaussian_equivalence
        import gaussian_equivalence_worker
        import torch
        cls.suite = gaussian_equivalence
        cls.worker = gaussian_equivalence_worker
        cls.torch = torch

    def test_serialized_fixtures_are_deterministic_and_dense(self):
        first = self.suite.make_fixtures()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "inputs.pt"
            self.torch.save(self.suite.make_fixtures(), path)
            second = self.torch.load(path, weights_only=True)
        self.assertEqual(len(first), 8)
        for name, fixture in first.items():
            for key, value in fixture["inputs"].items():
                self.assertTrue(self.torch.equal(value, second[name]["inputs"][key]))
            for key in ("rgb_upstream", "depth_upstream"):
                self.assertTrue(fixture[key].is_contiguous())
                self.assertTrue(self.torch.equal(fixture[key], second[name][key]))
        self.assertEqual({f["settings"]["antialiasing"] for f in first.values()}, {False, True})

    def test_exact_and_tolerant_metrics(self):
        t = self.torch
        ref = t.tensor([0.0, 1.0])
        self.assertTrue(self.suite.tensor_metrics(ref, ref + 1e-6, atol=2e-5)["passed"])
        self.assertFalse(self.suite.tensor_metrics(ref, ref + 1e-6, exact=True)["passed"])
        self.assertFalse(self.suite.tensor_metrics(ref, ref * float("nan"))["finite"])
        self.assertFalse(self.suite.tensor_metrics(ref, ref[:1])["passed"])
        self.assertIsNone(self.suite.tensor_metrics(t.zeros(1), t.zeros(1))["relative_l2"])

    def test_repeats_and_cross_renderer_results_are_separate(self):
        def result(rgb):
            return {"forward": {"rgb": self.torch.tensor([rgb])}, "backward": {}}

        groups = self.suite.compare_runs([result(1.0)] * 2, [result(1.0), result(2.0)])["forward/rgb"]
        self.assertTrue(groups["cross"][0]["passed"])
        self.assertFalse(groups["cross"][1]["passed"])
        self.assertTrue(groups["original_repeat"][0]["passed"])
        self.assertFalse(groups["controlled_repeat"][0]["passed"])

    def test_worker_rejects_import_outside_fresh_build(self):
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaisesRegex(RuntimeError, "Expected renderer package"):
                self.worker.load_renderer(Path(path), controlled=False)
            sys.path.remove(path)

    def test_worker_exercises_dense_objectives(self):
        from types import SimpleNamespace

        torch = self.torch

        def render(settings):
            def apply(**inputs):
                total = sum(t.sum() for t in inputs.values())
                h, w = settings["image_height"], settings["image_width"]
                return (total.expand(3, h, w), torch.ones(len(inputs["means3D"]), dtype=torch.int),
                        total.expand(1, h, w))
            return apply

        fake = SimpleNamespace(GaussianRasterizationSettings=dict, GaussianRasterizer=render)
        for fixture in self.suite.make_fixtures().values():
            result = self.worker.evaluate(fake, fixture, True, "cpu")
            grads = result["backward"]
            self.assertEqual(grads["combined"].keys(), fixture["inputs"].keys())
            for name in fixture["inputs"]:
                torch.testing.assert_close(grads["combined"][name], grads["rgb"][name] + grads["depth"][name])


if __name__ == "__main__":
    unittest.main()
