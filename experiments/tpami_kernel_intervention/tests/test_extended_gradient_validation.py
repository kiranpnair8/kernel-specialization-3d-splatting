import importlib.util
import itertools
from pathlib import Path
import sys
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires CPU PyTorch")
class ExtendedGradientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        cls.addClassCleanup(sys.path.pop, 0)
        import gpu_extended_gradient_validation as suite
        import torch
        cls.suite = suite
        cls.torch = torch

    def test_all_parameter_components_and_determinism(self):
        first = self.suite.fixtures()
        second = self.suite.fixtures()
        observed = {}
        for name, case in first.items():
            for key, value in case["inputs"].items():
                self.assertTrue(self.torch.equal(value, second[name]["inputs"][key]))
            for parameter, index, step in self.suite.probes(name, case["inputs"]):
                self.assertGreater(step, 0)
                observed.setdefault(parameter, set()).add(index)
        for key, size in (("means3D", 3), ("cov3D_precomp", 6), ("scales", 3),
                          ("rotations", 4), ("colors_precomp", 3)):
            self.assertTrue({(0, i) for i in range(size)} <= observed[key])
        self.assertEqual(observed["shs"], {(0, i, j) for i, j in itertools.product(range(16), range(3))})
        self.assertEqual(observed["screen_ndc"], {(0,), (1,)})

    def test_screen_projection_shift_preserves_view_geometry(self):
        case = self.suite.fixtures()["n5_cam1_precomputed_sh_aa0"]
        projector = case["settings"]["projmatrix"].double()
        means = case["inputs"]["means3D"].double()
        delta = 1e-5
        shifted = self.suite.shifted_projection(projector, 1, delta)
        difference = self.suite.project(means, shifted) - self.suite.project(means, projector)
        expected = self.torch.zeros_like(difference)
        expected[:, 1] = delta
        self.torch.testing.assert_close(difference, expected, rtol=0, atol=1e-10)
        self.assertTrue(self.torch.equal(projector[:, 2:], shifted[:, 2:]))

    def test_fixture_center_and_near_cutoff_parameters(self):
        cases = self.suite.fixtures()
        center = cases["center"]
        position = self.suite.project(center["inputs"]["means3D"], center["settings"]["projmatrix"])
        self.assertTrue(self.torch.equal(position, self.torch.zeros_like(position)))
        cutoff = cases["near_cutoff"]["inputs"]["opacities"][0, 0].item()
        self.assertLess(cutoff - self.suite.DEFAULT_STEP, 1 / 255)
        self.assertGreater(cutoff - self.suite.DEFAULT_STEP / 5, 1 / 255)

    def test_boundary_accounting_with_unchanged_radii(self):
        t = self.torch
        state = dict(active=t.tensor([True, False, False]), tiles=t.tensor([True, True, False]),
                     visibility=t.tensor([True]), order=(0,), sh_clamp=t.tensor([False]))
        alpha = dict(state, active=t.tensor([True, True, False]))
        tile = dict(state, active=t.tensor([True, False, True]), tiles=t.tensor([True, True, True]))
        self.assertEqual(self.suite.boundary_delta(state, alpha)["alpha_cutoff_flips"], 1)
        self.assertEqual(self.suite.boundary_delta(state, alpha)["tile_coverage_pixel_changes"], 0)
        self.assertEqual(self.suite.boundary_delta(state, tile)["active_tile_flips"], 1)
        self.assertEqual(self.suite.boundary_delta(state, tile)["tile_coverage_pixel_changes"], 1)
        self.assertEqual(self.suite.boundary_delta(state, dict(state, order=()))["depth_order_changes"], 1)

    def test_data_reduction_counts_only_prespecified_steps(self):
        metrics = self.suite.comparison(1., 1.005)
        self.assertTrue(metrics["close"])
        self.assertFalse(self.suite.comparison(1., 1.05)["close"])
        self.assertFalse(self.suite.comparison(float("inf"), 1.)["close"])
        rows = [dict(primary=True, status="pass", **metrics),
                dict(primary=True, status="boundary", **metrics),
                dict(primary=False, status="fail", **metrics)]
        summary = self.suite.summarize(rows)
        self.assertEqual((summary["primary"], summary["passed"], summary["boundary"], summary["failed"]),
                         (2, 1, 1, 0))

    def test_end_to_end_with_differentiable_cpu_stub(self):
        t = self.torch

        def rasterize(settings, inputs):
            # Deliberately simple smooth function with a backward-only NDC
            # placeholder. This exercises the harness, not CUDA gradients.
            xy = self.suite.project(inputs["means3D"], settings["projmatrix"])
            placeholder = inputs["means2D"][:, :2]
            xy = xy + (placeholder - placeholder.detach())
            signal = 1 + xy.sum() + inputs["opacities"].sum() + inputs["cov3D_precomp"].sum()
            rgb = (signal * inputs["colors_precomp"][0]).reshape(3, 1, 1)
            depth = signal.expand(1, 33, 33)
            return rgb.expand(3, 33, 33), t.tensor([64]), depth

        def difference(plus, minus, weights):
            return ((plus.double() - minus.double()) * weights.double()).sum()

        invariants, rows, order = self.suite.measure_case(
            rasterize, None, "center", self.suite.fixtures()["center"], 2, difference, device="cpu"
        )
        self.assertTrue(all(invariants.values()), invariants)
        self.assertEqual(order, (0,))
        summary = self.suite.summarize(rows)
        self.assertEqual(summary["primary"], summary["passed"])
        self.assertEqual(summary["boundary"], 0)
