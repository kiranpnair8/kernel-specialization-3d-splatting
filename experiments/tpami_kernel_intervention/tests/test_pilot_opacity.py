import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires CPU PyTorch")
class PilotOpacityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = str(Path(__file__).resolve().parents[1] / "scripts")
        sys.path.insert(0, path)
        cls.addClassCleanup(sys.path.remove, path)
        import pilot_opacity
        import torch
        cls.monitor, cls.torch = pilot_opacity, torch

    def model(self, values, activated=None):
        raw = self.torch.tensor(values, dtype=self.torch.float32, requires_grad=True)
        return SimpleNamespace(_opacity=raw, get_opacity=raw.sigmoid() if activated is None else
                               self.torch.tensor(activated, dtype=self.torch.float32), optimizer=None)

    def test_finite_upper_saturation_requires_probe_and_zero_raw_gradient(self):
        model = self.model([0., 20.])
        model.get_opacity.sum().backward()
        self.assertEqual(model.get_opacity.tolist(), [.5, 1.])
        self.assertEqual(model._opacity.grad.tolist(), [.25, 0.])
        self.assertEqual(self.monitor.saturation_count(model, boundary_probe_passed=True), 1)
        with self.assertRaisesRegex(RuntimeError, "verified"):
            self.monitor.saturation_count(model, boundary_probe_passed=False)
        model._opacity.grad[-1] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "gradient"):
            self.monitor.saturation_count(model, boundary_probe_passed=True)

    def test_unsafe_endpoints_and_nonfinite_logits_fail(self):
        for model, reason in (
            (self.model([-1000.]), "Zero opacity"),
            (self.model([float("inf")]), "Nonfinite"),
            (self.model([float("nan")]), "Nonfinite"),
            (self.model([0.], [1.1]), "outside"),
            (self.model([0.], [1.]), "verified"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(RuntimeError, reason):
                self.monitor.saturation_count(model, boundary_probe_passed=True)

    def test_production_reset_formula_and_support_endpoints(self):
        import ast
        from experiments.tpami_kernel_intervention.kernel_reference import support_radius_multiplier

        vendor = Path(__file__).resolve().parents[1] / "vendor/gaussian-splatting"
        file = vendor / "utils/general_utils.py"
        inverse = next(node for node in ast.parse(file.read_text(encoding="utf-8")).body
                       if isinstance(node, ast.FunctionDef) and node.name == "inverse_sigmoid")
        env = {"torch": self.torch}
        exec(compile(ast.Module(body=[inverse], type_ignores=[]), str(file), "exec"), env)
        values = self.torch.tensor([0., 1.]).clamp_max(.01)
        logits = env["inverse_sigmoid"](values)
        self.assertTrue(self.torch.isneginf(logits[0]))
        self.assertAlmostEqual(logits[1].sigmoid().item(), .01)
        for beta in (1, 2, 4):
            self.assertGreater(support_radius_multiplier(beta, 1.), 0)
        self.assertIsNone(support_radius_multiplier(1, 0.))
        self.assertEqual(support_radius_multiplier(2, 0.), 3.)
        self.assertIsNone(support_radius_multiplier(4, 0.))

    def test_diagnostics_remain_json_safe_and_persist(self):
        model = self.model([-1000., 20., float("nan"), float("inf"), 2.],
                           [0., 1., float("nan"), float("inf"), 1.1])
        model._opacity.grad = self.torch.tensor([0., 0., float("nan"), float("inf"), 0.])
        data = self.monitor.opacity_report(model, 1, 1401, "after_backward", "example")
        self.assertEqual((data["exact_zero"], data["exact_one"], data["out_of_range"]), (1, 1, 2))
        self.assertEqual((data["zero_fraction"], data["one_fraction"]), (.2, .2))
        self.assertEqual(data["raw_logits"]["min"], -1000.)
        self.assertEqual(data["activated"]["nan"], 1)
        self.assertEqual(data["opacity_gradient"]["inf"], 1)
        self.assertFalse(data["gradient_finite"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "opacity.jsonl"
            self.monitor.persist(path, data)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), data)
