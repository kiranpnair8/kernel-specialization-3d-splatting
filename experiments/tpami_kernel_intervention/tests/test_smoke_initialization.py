import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires CPU PyTorch")
class SmokeInitializationTests(unittest.TestCase):
    def test_fixture_runs_vendored_exposure_and_xyz_schedulers(self):
        import torch
        from gpu_bounded_training_smoke import check_exposure, initialize_fixture_model

        # Execute the production methods without importing the CUDA-only
        # model dependencies. Redirect the two training_setup allocations
        # to CPU and supply distinct, deterministic scheduler callables.
        root = Path(__file__).resolve().parents[1] / "vendor/gaussian-splatting"
        path = root / "scene/gaussian_model.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "GaussianModel")
        methods = {"get_xyz", "get_exposure", "get_exposure_from_name", "training_setup", "update_learning_rate"}
        cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in methods]
        env = dict(torch=SimpleNamespace(zeros=lambda shape, **_: torch.zeros(shape), optim=torch.optim),
                   get_expon_lr_func=lambda lr_init, lr_final, **_: lambda step: lr_init / (step + 1))
        exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), env)
        model = env["GaussianModel"]()
        model.optimizer_type = "default"
        cameras = [SimpleNamespace(image_name=name) for name in ("camera_b", "camera_a")]
        tensors = dict(_xyz=torch.zeros(3, 3), _features_dc=torch.zeros(3, 1, 3),
                       _features_rest=torch.zeros(3, 15, 3), _opacity=torch.zeros(3, 1),
                       _scaling=torch.zeros(3, 3), _rotation=torch.eye(4)[:3])
        initialize_fixture_model(model, tensors, cameras, extent=2., device="cpu")
        self.assertIsNone(model.pretrained_exposures)
        self.assertEqual(model.exposure_mapping, {"camera_b": 0, "camera_a": 1})
        self.assertEqual(model.max_radii2D.shape, (3,))
        for index, camera in enumerate(cameras):
            exposure = model.get_exposure_from_name(camera.image_name)
            torch.testing.assert_close(exposure, torch.eye(3, 4))
            self.assertEqual(exposure.data_ptr(), model.get_exposure[index].data_ptr())

        options = SimpleNamespace(percent_dense=.1, position_lr_init=.004, position_lr_final=.001,
                                  position_lr_delay_mult=.01, position_lr_max_steps=10, feature_lr=.01,
                                  opacity_lr=.01, scaling_lr=.01, rotation_lr=.01, exposure_lr_init=.02,
                                  exposure_lr_final=.001, exposure_lr_delay_steps=0,
                                  exposure_lr_delay_mult=0., iterations=8)
        model.training_setup(options)
        self.assertEqual(model.denom.shape, (3, 1))
        self.assertEqual(model.xyz_gradient_accum.shape, (3, 1))
        self.assertEqual(model.update_learning_rate(1), .004)
        self.assertEqual(check_exposure(model, "camera_a", 1), .01)
        model.get_exposure_from_name("camera_a").sum().backward()
        model.exposure_optimizer.step()
        model.exposure_optimizer.zero_grad(set_to_none=True)
        self.assertIsNone(model.get_exposure.grad)
        self.assertIn(model.get_exposure, model.exposure_optimizer.state)
        self.assertEqual(model.update_learning_rate(3), .002)
        self.assertEqual(check_exposure(model, "camera_b", 3), .005)
