import importlib.util
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from types import SimpleNamespace


_path = Path(__file__).resolve().parents[1] / "scripts/room_pilot.py"
_spec = importlib.util.spec_from_file_location("room_pilot", _path)
pilot = importlib.util.module_from_spec(_spec)
sys.path.insert(0, str(_path.parent))
try:
    _spec.loader.exec_module(pilot)
finally:
    sys.path.pop(0)


class RoomPilotTests(unittest.TestCase):
    def test_iteration_2000_stops_after_normal_step_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            state = dict(iteration=1999, cursor=1999)
            trace = []
            samples = pilot.TrainingSamples(lambda: None)

            class Base:
                def update_learning_rate(self, i):
                    trace.append(("lr", i))

            train = SimpleNamespace(GaussianModel=Base, network_gui=SimpleNamespace(try_connect=lambda: None))

            def loop():
                model = train.GaussianModel()
                for i in (2000, 2001):
                    model.update_learning_rate(i)
                    trace.append(("densify", i))
                    # Match the vendored loop's strict less-than update gate.
                    if i < pilot.ITERATIONS:
                        trace.append(("adam", i))
                    state.update(iteration=i, cursor=i)
                    if i == 2000:
                        (run / "chkpnt2000.pth").write_bytes(b"post-Adam checkpoint")
                        trace.append(("save", i))
                        samples.record(dict(iteration=i))

            train.training = loop
            wrapper = pilot.timed_model(Base, samples, lambda i: pilot.stop_at_checkpoint(i, 2000, state, run))
            pilot.execute_training(train, run / "training.jsonl", samples, (), {"GaussianModel": wrapper},
                                   allow_endpoint=True)
            self.assertEqual(trace, [("lr", 2000), ("densify", 2000), ("adam", 2000), ("save", 2000)])
            self.assertEqual(json.loads((run / "training.jsonl").read_text())["iteration"], 2000)

    def test_execute_training_drives_lr_and_flushes_first_and_final_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "training.jsonl"
            sync = []
            ticks = iter((1.0, 1.125, 2.0, 2.25))
            samples = pilot.TrainingSamples(lambda: sync.append("sync"), clock=lambda: next(ticks))
            lr_calls = []

            class BaseModel:
                def update_learning_rate(self, iteration):
                    lr_calls.append(iteration)
                    return 0.01

            train = SimpleNamespace(GaussianModel=BaseModel, network_gui=SimpleNamespace(try_connect=lambda: None))
            train.training_report = lambda *_: self.fail("Unpatched report callback")

            def loop():
                model = train.GaussianModel()
                for iteration in range(1, 101):
                    self.assertEqual(model.update_learning_rate(iteration), 0.01)
                    if iteration == 1:
                        self.assertEqual(path.read_text(encoding="utf-8"), "")
                    if iteration == 2:
                        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["iteration"], 1)
                    if iteration in (1, 100):
                        train.training_report(iteration)

            train.training = loop
            pilot.execute_training(train, path, samples, (), dict(
                GaussianModel=pilot.timed_model(BaseModel, samples),
                training_report=lambda iteration: samples.record(dict(iteration=iteration)),
            ))
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["iteration"] for row in rows], [1, 100])
            self.assertEqual([row["iteration_wall_ms_including_monitoring"] for row in rows], [125., 250.])
            self.assertEqual(sync, ["sync"] * 4)
            self.assertEqual(lr_calls, list(range(1, 101)))
            self.assertIsNone(samples.stream)
            self.assertIs(train.GaussianModel, BaseModel)

    def test_partial_archive_preserves_verified_beta1_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            completed, partial = root / "beta1", root / "beta2"
            completed.mkdir()
            partial.mkdir()
            (partial / "training.jsonl").touch()
            (partial / "extra.log").write_text("previous crash", encoding="utf-8")
            manifest = dict(initial_sha256="shared", camera_order_sha256="plan",
                            runtime={"extension_sha256": "binary"}, train_metric_views=["train"],
                            heldout_cameras=[{"name": "test"}])
            evidence = {"milestone_counts": dict.fromkeys(pilot.MILESTONES, 7)}
            scores = dict(psnr=30., ssim=.95, lpips=.04)
            evaluations = []
            for iteration in pilot.MILESTONES:
                ckpt = completed / f"chkpnt{iteration}.pth"
                ckpt.write_bytes(f"checkpoint {iteration}".encode())
                evaluations.append(dict(iteration=iteration, primitives=7, restored=True, train=scores,
                                        heldout=scores, checkpoint_sha256=pilot.file_digest(ckpt)))
                for split, camera in (("train", "train"), ("heldout", "test")):
                    directory = completed / "evaluation" / f"iter{iteration}" / split
                    directory.mkdir(parents=True)
                    (directory / "00000.png").write_bytes(b"render")
                    pilot.write_json(directory / "metrics.json", [dict(camera=camera, file="00000.png", **scores)])
            summary = dict(initial_sha256="shared", camera_order_sha256="plan", extension_sha256="binary",
                           iterations=pilot.ITERATIONS, evaluation=evaluations, evaluation_directory="evaluation")
            pilot.write_json(completed / "summary.json", summary)
            self.assertEqual(pilot.verify_completed_evaluation(completed, manifest, evidence), summary)
            originals = {file: file.read_bytes() for file in completed.rglob("*") if file.is_file()}
            with self.assertRaises(pilot.IncompleteTraining) as failure:
                pilot.completed_training(partial, [], pilot.ITERATIONS, pilot.MILESTONES, pilot.INTERVAL)
            archived = pilot.archive_partial_attempt(root, 2, failure.exception)
            self.assertFalse(partial.exists())
            self.assertEqual((archived / "training.jsonl").stat().st_size, 0)
            self.assertEqual((archived / "extra.log").read_text(encoding="utf-8"), "previous crash")
            self.assertTrue((archived.parent / "archive.json").is_file())
            partial.mkdir()
            for path, data in originals.items():
                self.assertEqual(path.read_bytes(), data)
            with self.assertRaisesRegex(ValueError, "Only beta"):
                pilot.archive_partial_attempt(root, 1, "do not archive")
            (completed / "chkpnt3000.pth").write_bytes(b"changed checkpoint")
            with self.assertRaisesRegex(ValueError, "checkpoint evidence differs"):
                pilot.verify_completed_evaluation(completed, manifest, evidence)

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
