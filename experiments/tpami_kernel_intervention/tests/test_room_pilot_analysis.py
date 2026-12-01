import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("PIL"), "Requires NumPy and Pillow")
class RoomPilotAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        sys.path.insert(0, scripts)
        cls.addClassCleanup(sys.path.remove, scripts)
        import analyze_room_pilot
        import numpy
        cls.analysis, cls.np = analyze_room_pilot, numpy

    def test_nonoverlap_border_coverage_and_weighted_oracle(self):
        np = self.np
        errors = np.ones((3, 5, 3))
        errors[:2, :4, 0] = 0.
        errors[2:, :, 1] = 0.
        cost, areas = self.analysis.units(errors, 2)
        np.testing.assert_array_equal(areas, [[4, 4, 2], [2, 2, 1]])
        individual, oracle = self.analysis.oracle_and_individual(cost, areas)
        np.testing.assert_allclose(individual, [7/15, 10/15, 1])
        self.assertAlmostEqual(oracle, 2/15)
        direct, pixel_oracle = self.analysis.oracle_and_individual(*self.analysis.units(errors, 1))
        np.testing.assert_allclose(direct, individual)
        self.assertLessEqual(pixel_oracle, oracle)

    def test_tie_is_inclusive_and_does_not_affect_oracle(self):
        costs = self.np.array([[[0., 0., .01], [0., .125, .25], [.25, .125, .0]]])
        self.np.testing.assert_array_equal(self.analysis.winner_labels(costs, 0), [[3, 0, 2]])
        self.np.testing.assert_array_equal(self.analysis.winner_labels(costs, .125), [[3, 3, 3]])

    def test_paired_bootstrap_preserves_views(self):
        deltas = [1., 2., -3.]
        # Explicit view resamples, including a repeated view.
        draws = self.np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]])
        self.np.testing.assert_allclose(self.analysis.ci(deltas, draws), [-2.8, 1.95])
        self.assertTrue(self.np.isnan(self.analysis.relative_gain(0., 0.)))

    def test_gt_hash_fails_closed_on_pixel_mismatch(self):
        from PIL import Image

        np = self.np
        rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        expected = np.ascontiguousarray(rgb.transpose(2, 0, 1).astype(np.float32) / np.float32(255))
        digest = hashlib.sha256(repr((expected.shape, "torch.float32")).encode())
        digest.update(expected.tobytes())
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "view.png"
            Image.fromarray(rgb).save(image)
            np.testing.assert_array_equal(self.analysis.original_rgb(image, 3, 2, digest.hexdigest()),
                                          expected.transpose(1, 2, 0))
            with self.assertRaisesRegex(ValueError, "manifest"):
                self.analysis.original_rgb(image, 3, 2, "wrong-hash")

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Requires Matplotlib")
    def test_saved_view_analysis_writes_pngs_figures_and_all_scales(self):
        import contextlib
        import io
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from PIL import Image

        np = self.np
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images, output = root / "gt", root / "analysis"
            images.mkdir()
            output.mkdir()
            pixels = np.zeros((3, 5, 3), dtype=np.uint8)
            tensor_shape = (3, 3, 5)
            digest = hashlib.sha256(repr((tensor_shape, "torch.float32")).encode())
            digest.update(np.zeros(tensor_shape, dtype=np.float32).tobytes())
            cameras = [dict(name=f"{i:05d}.png", width=5, height=3, rgb_sha256=digest.hexdigest())
                       for i in range(39)]
            for camera in cameras:
                Image.fromarray(pixels).save(images / camera["name"])
            summaries = {}
            for beta in self.analysis.BETAS:
                summaries[beta] = {"evaluation_directory": "evaluation"}
                path = self.analysis.eval_directory(root / f"beta{beta}", summaries[beta], 2000)
                path.mkdir(parents=True)
                self.analysis.write_json(path / "metrics.json", [
                    dict(camera=c["name"], file=c["name"], psnr=30.-beta, ssim=.9, lpips=.2)
                    for c in cameras
                ])
                for camera in cameras:
                    Image.fromarray(pixels + beta).save(path / camera["name"])
            draws = np.random.default_rng(2027).integers(39, size=(5, 39))
            with contextlib.redirect_stdout(io.StringIO()):
                result = self.analysis.analyze_views(root, output, {"heldout_cameras": cameras}, summaries,
                                                     images, draws, plt)
            self.assertEqual(len(result["local"]), 12)
            self.assertTrue((output / "local_sensitivity.pdf").is_file())
            self.assertTrue((output / "example_00038.png").is_file())
            with Image.open(output / "maps/00000/winner_p64_tau0.png") as winner:
                self.assertEqual(winner.size, (5, 3))
                self.assertEqual(winner.getpixel((4, 2)), 0)
