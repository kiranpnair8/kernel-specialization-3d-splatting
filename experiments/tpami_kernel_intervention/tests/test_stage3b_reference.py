import importlib.util
from pathlib import Path
import sys
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires CPU PyTorch")
class Stage3BReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        cls.addClassCleanup(sys.path.pop, 0)
        import gpu_extended_gradient_validation as suite
        import gpu_stage3b_diagnostic as diagnostic
        import stage3b_reference as reference
        import torch
        cls.suite, cls.diagnostic, cls.ref, cls.t = suite, diagnostic, reference, torch

    def tensor(self, values, *, grad=False):
        return self.t.tensor(values, dtype=self.t.float64, requires_grad=grad)

    def test_missing_scale_multiplier_against_autograd(self):
        t = self.t
        rotation = t.nn.functional.normalize(self.tensor([[0.82, -0.27, 0.34, 0.22]]), dim=1)
        weight = self.tensor([[2., -0.3, 0.4], [-0.3, 0.5, -0.17], [0.4, -0.17, 0.8]])
        for modifier in self.diagnostic.MODIFIERS:
            raw = self.tensor([[0.12, 0.19, 0.28]], grad=True)
            scaled = (raw * modifier).detach().requires_grad_()
            objective = (self.ref.covariance_from_scale(raw, rotation, modifier) * weight).sum()
            actual, = t.autograd.grad(objective, raw)
            inherited, = t.autograd.grad((self.ref.covariance_from_scale(scaled, rotation, 1.) * weight).sum(), scaled)
            t.testing.assert_close(actual, modifier * inherited, rtol=1e-13, atol=1e-13)
            if modifier != 1:
                self.assertGreater(float((actual - inherited).abs().max()), 0.02)

    def test_compensation_unfiltered_covariance_and_clipping(self):
        t = self.t
        opacity = self.tensor(0.46, grad=True)
        h = 0.3
        for values in ([0.74, 0.22, 1.31], [2e-5, 4e-6, 3e-5]):
            packed = self.tensor(values, grad=True)
            x, z, y = packed.unbind()
            cov = t.stack((x, z, z, y)).reshape(2, 2)
            _, effective = self.ref.effective_opacity(cov, opacity, True)
            derivative, opacity_gradient = t.autograd.grad(effective, (packed, opacity))
            det_filtered = (x + h) * (y + h) - z*z
            ratio = (x*y - z*z) / det_filtered
            t.testing.assert_close(opacity_gradient, ratio.clamp_min(2.5e-5).sqrt())
            if ratio <= 2.5e-5:
                t.testing.assert_close(derivative, t.zeros_like(derivative))
                continue
            vector = t.stack((y*(y+h) + z*z, -2*z*(h+x+y), x*(x+h) + z*z))
            expected = opacity * h * vector / (2 * ratio.sqrt() * det_filtered.square())
            t.testing.assert_close(derivative, expected, rtol=1e-13, atol=1e-13)
            wrong_vector = t.stack(((y+h)*(y+2*h)+z*z, -2*z*(3*h+x+y), (x+h)*(x+2*h)+z*z))
            wrong_det = (x+2*h)*(y+2*h)-z*z
            inherited = opacity*h*wrong_vector / (2 * ratio.sqrt() * wrong_det.square())
            self.assertGreater((derivative - inherited).abs().max().item(), 0.01)

    def test_fixed_support_projection_and_packed_covariance_gradients(self):
        t = self.t
        fixture = self.suite.fixtures()["center"]
        settings = {k: v.double() if t.is_tensor(v) else v for k, v in fixture["settings"].items()}
        settings.update(kernel_beta=4, antialiasing=True)
        inputs = {k: v.double().requires_grad_() for k, v in fixture["inputs"].items()}
        # Use an off-axis mean and an off-center active pixel for nonzero
        # derivatives through perspective and the conic.
        inputs["means3D"] = self.tensor([[0.21, -0.13, 1.65]], grad=True)
        mask = t.zeros((1, 33, 33), dtype=t.bool)
        mask[0, 17, 18] = True
        packed = inputs["cov3D_precomp"]

        def objective(value):
            rgb, depth = self.ref.fixed_support_render(settings, dict(inputs, cov3D_precomp=value), mask, (0,))
            return rgb.sum() + depth.sum()

        self.assertTrue(t.autograd.gradcheck(objective, (packed,), eps=1e-6))
        grad, = t.autograd.grad(objective(packed), packed)
        self.assertTrue(bool((grad.abs() > 1e-8).all()))

    def test_exact_center_cusp_prediction(self):
        t = self.t
        fixture = self.suite.fixtures()["center"]
        settings = {k: v.double() if t.is_tensor(v) else v for k, v in fixture["settings"].items()}
        settings["kernel_beta"] = 1
        inputs = {k: v.double().requires_grad_() for k, v in fixture["inputs"].items()}
        mask = t.zeros((1, 33, 33), dtype=t.bool)
        mask[0, 16, 16] = True

        for channel, weights in enumerate((fixture["rgb_upstream"], fixture["depth_upstream"])):
            def loss_at(screen):
                outputs = self.ref.fixed_support_render(settings, dict(inputs, means2D=screen), mask, (0,))
                return (outputs[channel] * weights).sum()

            center = inputs["means2D"]
            expected, = t.autograd.grad(loss_at(center), center)
            t.testing.assert_close(expected, t.zeros_like(expected))
            for axis in (0, 1):
                direction = t.zeros_like(center)
                direction[0, axis] = 1e-5
                left = (loss_at(center) - loss_at(center - direction)) / 1e-5
                right = (loss_at(center + direction) - loss_at(center)) / 1e-5
                self.assertLess((left * right).item(), 0)
                # The division by h amplifies double output rounding.
                t.testing.assert_close(left, -right, rtol=0, atol=1e-10)

    def test_historical_cusp_failure_is_retained(self):
        row = dict(parameter="screen_ndc", status="cusp_fail", primary=True)
        report = {"cases": [{"case": "center", "beta": 1, "comparisons": [row]}]}
        self.assertEqual(self.diagnostic.historical_center(report), [dict(row, beta=1)])
