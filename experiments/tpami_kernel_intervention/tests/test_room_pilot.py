import importlib.util
from pathlib import Path
import random
import sys
import tempfile
import unittest


_path = Path(__file__).resolve().parents[1] / "scripts/room_pilot.py"
_spec = importlib.util.spec_from_file_location("room_pilot", _path)
pilot = importlib.util.module_from_spec(_spec)
sys.path.insert(0, str(_path.parent))
try:
    _spec.loader.exec_module(pilot)
finally:
    sys.path.pop(0)


class RoomPilotTests(unittest.TestCase):
    def test_camera_plan_randomness_is_isolated(self):
        cameras = ["a", "b", "c", "d"]
        plan = pilot.camera_plan(cameras, iterations=11)
        for _ in range(19):
            random.random()
        self.assertEqual(plan, pilot.camera_plan(cameras, iterations=11))
        self.assertNotEqual(plan, pilot.camera_plan(cameras, iterations=11, seed=43))
        for offset in (0, 4):
            self.assertEqual(set(row["camera"] for row in plan[offset:offset+4]), set(cameras))
        with self.assertRaises(ValueError):
            pilot.camera_plan(["a", "a"])

    def test_comparison_verifies_all_betas_and_observed_camera_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "shared").mkdir()
            plan = pilot.camera_plan(["a", "b", "c"])
            path = root / "shared/camera_order.json"
            pilot.write_json(path, plan)
            plan_hash = pilot.file_digest(path)
            pilot.write_json(root / "manifest.json",
                             dict(initial_sha256="init", camera_order_sha256=plan_hash,
                                  runtime={"extension_sha256": "corrected"}))
            order = [r["camera"] for r in plan]
            values = dict(psnr=15., ssim=.5, lpips=.4)
            evaluations = [dict(iteration=i, restored=True, primitives=10, train=values, heldout=values)
                           for i in pilot.MILESTONES]
            self.assertEqual(pilot.compare(root)["runs"][0]["status"], "incomplete")
            for beta in pilot.BETAS:
                folder = root / f"beta{beta}"
                folder.mkdir()
                pilot.write_json(folder / "camera_order.json", order)
                pilot.write_json(folder / "summary.json",
                                 dict(initial_sha256="init", extension_sha256="corrected",
                                      camera_order_sha256=plan_hash, iterations=pilot.ITERATIONS,
                                      evaluation=evaluations))
            self.assertEqual(pilot.compare(root)["status"], "passed")
            found = root / "beta4/camera_order.json"
            found.write_text('["wrong"]', encoding="utf-8")
            self.assertEqual(pilot.compare(root)["runs"][-1]["status"], "failed")
