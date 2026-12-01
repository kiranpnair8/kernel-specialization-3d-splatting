import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    from pilot_recovery import completed_training, numpy_metadata_globals, restricted_load, validate_checkpoint_layout
finally:
    sys.path.pop(0)


class PilotRecoveryTests(unittest.TestCase):
    def test_recovery_requires_evidence_and_reports_saturation(self):
        def dump(path, content):
            path.write_text(json.dumps(content), encoding="utf-8")

        milestones = (500, 1000, 2000, 3000)
        plan = [{"camera": "fixture"}] * 3000
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "missing completion evidence.*chkpnt3000"):
                completed_training(root, plan, 3000, milestones, 100)
            for i in milestones:
                (root / f"chkpnt{i}.pth").write_bytes(b"presence check only")
            dump(root / "camera_order.json", ["fixture"] * 3000)
            observations = [dict(iteration=i, camera="fixture", finite=True, loss=.2, l1=.1,
                                 dssim=.6, primitives=5, peak_allocated_bytes=250)
                            for i in (1, *range(100, 3001, 100))]
            (root / "training.jsonl").write_text("".join(json.dumps(r) + "\n" for r in observations), encoding="utf-8")
            counts = dict(cloned=0, split_children=0, split_parents=0, pruned=0)
            dump(root / "topology.json", dict(
                events=[dict(iteration=i, before=5, after=5, size_based=False, counts=counts)
                        for i in range(600, 3001, 100)], opacity_resets=[dict(iteration=3000)]))
            base = dict(exact_zero=0, out_of_range=0, gradient_finite=True, raw_logits={"nan": 0, "inf": 0},
                        activated={"nan": 0, "inf": 0}, opacity_adam_finite={"exp_avg": True})
            opacity = [dict(base, iteration=1500, phase="after_backward", exact_one=2, one_fraction=.4),
                       dict(base, iteration=3000, phase="after_opacity_reset", exact_one=0, one_fraction=0)]
            (root / "opacity_diagnostics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in opacity),
                                                           encoding="utf-8")
            result = completed_training(root, plan, 3000, milestones, 100)
            self.assertEqual(result["opacity"]["first_upper_iteration"], 1500)
            self.assertEqual(result["opacity"]["max_exact_one"], 2)
            self.assertEqual(result["milestone_counts"][3000], 5)
            dump(root / "camera_order.json", ["fixture"] * 2999)
            with self.assertRaisesRegex(ValueError, "camera sequence"):
                completed_training(root, plan, 3000, milestones, 100)

    @unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("torch"), "Requires NumPy and PyTorch")
    def test_restricted_checkpoint_metadata_and_unknown_global(self):
        import zipfile
        import numpy as np
        import torch
        from pathlib import PurePosixPath

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "checkpoint.pth"
            fields = [torch.zeros(shape) for shape in ((3, 3), (3, 1, 3), (3, 15, 3), (3, 3),
                                                        (3, 4), (3, 1), (3,), (3, 1), (3, 1))]
            torch.save(((0, *fields, {"param_groups": [{"lr": np.float64(.003)}]}, np.float32(4.25)), 500),
                       checkpoint)
            saved, iteration = restricted_load(checkpoint, map_location="cpu")
            optimizer, extent = saved[-2:]
            self.assertEqual(iteration, 500)
            self.assertIs(type(extent), np.float32)
            self.assertIs(type(optimizer["param_groups"][0]["lr"]), np.float64)
            self.assertEqual(validate_checkpoint_layout(saved, iteration, 500, 3, 4.25), 3)
            with self.assertRaisesRegex(ValueError, "metadata"):
                validate_checkpoint_layout(saved, iteration, 1000, 3, 4.25)
            alternate = Path(tmp) / "alternate.pth"
            with zipfile.ZipFile(checkpoint) as original, zipfile.ZipFile(alternate, "w") as writer:
                for name in original.namelist():
                    data = original.read(name)
                    if name.endswith("/data.pkl"):
                        current = b"cnumpy._core.multiarray\nscalar\n"
                        legacy = b"cnumpy.core.multiarray\nscalar\n"
                        first, second = (current, legacy) if current in data else (legacy, current)
                        self.assertIn(first, data)
                        data = data.replace(first, second)
                    writer.writestr(name, data)
            self.assertEqual(restricted_load(alternate, map_location="cpu")[1], 500)
            # Emulate the resolver in PyTorch 2.5.1, which reads
            # __module__/__name__ on every entry and crashes on tuples.
            def callable_only_resolver():
                return {f"{item.__module__}.{item.__name__}": item
                        for item in torch.serialization.get_safe_globals()}

            before = list(torch.serialization.get_safe_globals())
            with patch.object(torch._weights_only_unpickler, "_get_user_allowed_globals", callable_only_resolver):
                for path in (checkpoint, alternate):
                    restored, step = restricted_load(path, map_location="cpu")
                    self.assertEqual(step, 500)
                    self.assertIs(type(restored[-1]), np.float32)
                    self.assertIs(type(restored[-2]["param_groups"][0]["lr"]), np.float64)
            self.assertCountEqual(torch.serialization.get_safe_globals(), before)
            torch.save(PurePosixPath("unknown-global"), checkpoint)
            with self.assertRaisesRegex(Exception, "Unsupported global"):
                restricted_load(checkpoint, map_location="cpu")

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires NumPy")
    def test_callable_decoders_reject_other_dtypes_and_payloads(self):
        import numpy as np

        entries = numpy_metadata_globals(np)
        self.assertTrue(all(callable(item) for item in entries))
        for decoder in entries[-2:]:
            with self.assertRaisesRegex(ValueError, "one float32 or float64"):
                decoder(np.dtype("int64"), b"\0" * 8)
            with self.assertRaisesRegex(ValueError, "one float32 or float64"):
                decoder(np.dtype("float32"), b"\0" * 8)
