from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from experiments.board_factorial.policy import ONLINE_METHOD
from .import_quality_run import _legacy_samples, discover_runs, import_run
from .quality_library import append_batch, condition_metadata, create_library, library_info, load_snapshot
from .vision import IMAGE_SIZE, K


class QualityImportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name).resolve()
        self.run = root / "legacy_run"
        self.libraries = root / "libraries"
        (self.run / "images").mkdir(parents=True)
        pose = np.eye(4)
        pose[2, 3] = .6
        self.summary = dict(method=ONLINE_METHOD, budget=2, robot_version="696", backend="Isaac RTX live",
                            K=K.tolist(), heldout_ids=[99], T_gripper_camera=np.eye(4).tolist(),
                            T_base_board=pose.tolist())
        self.write("summary.json", self.summary)
        self.write("actions.json", [dict(id=i, T_base_gripper=np.eye(4).tolist()) for i in (41, 42)])
        self.write("selected_calibration.json", {"T_gripper_camera": "validation-selected: never read"})
        for i in (41, 42, 99):
            Image.new("RGB", IMAGE_SIZE, (i, 0, 0)).save(self.run / "images" / f"view_{i:03d}.png")
        audit = []
        for i in (1, 2):
            before = dict(prediction=None if i == 1 else .42, reference=None if i == 1 else .8)
            audit.append(dict(attempt=i, view_id=40+i, success=i == 2, corners=12 if i == 2 else 0,
                              features=None if i == 1 else [1., 2., .8, .05],
                              visible_corners=None if i == 1 else 24, p=before, r=before))
        (self.run / "online_quality.jsonl").write_text("\n".join(map(json.dumps, audit)), encoding="utf-8")

    def write(self, name, data):
        (self.run / name).write_text(json.dumps(data), encoding="utf-8")

    def test_discover_online_acquisitions_from_paired_experiment(self):
        experiment = self.run.parent / "paired_trial"
        summaries = [("seed_7", "first", self.summary), ("seed_19", "second", self.summary),
                     ("seed_7", "baseline", dict(self.summary, method="crv_board_pose_anneal")),
                     ("seed_42", "recorded", dict(self.summary, backend="Isaac RTX replay"))]
        for seed, folder, summary in summaries:
            run = experiment / "runs" / seed / folder
            run.mkdir(parents=True)
            (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        first, second = [experiment / "runs" / seed / folder for seed, folder, _ in summaries[:2]]
        self.assertEqual(set(discover_runs(experiment)), {first, second})
        self.assertEqual(set(discover_runs(experiment / "runs")), {first, second})
        self.assertEqual(discover_runs(first.parent), [first])
        self.assertEqual(discover_runs(second), [second])
        with self.assertRaisesRegex(ValueError, "没有在线质量评估"):
            discover_runs(experiment / "runs" / "seed_42")

    def test_import_backfills_and_preserves_scores_and_source(self):
        before = {p.relative_to(self.run): p.read_bytes() for p in self.run.rglob("*") if p.is_file()}
        library = import_run(self.run, root=self.libraries)
        import_run(self.run, library=library)
        rows = load_snapshot(library)["samples"]
        self.assertEqual(library_info(library)["batch_count"], 1)
        self.assertEqual([r["view_id"] for r in rows], [41, 42])
        self.assertFalse(rows[0]["success"])
        self.assertEqual(rows[0]["geometry_source"], "bootstrap")
        self.assertEqual(rows[0]["bootstrap_estimate"], "final_training_estimate")
        self.assertEqual(len(rows[0]["features"]), 4)
        self.assertIsNone(rows[0]["before"]["p"]["prediction"])
        self.assertEqual(rows[1]["before"]["p"], dict(prediction=.42, reference=.8))
        self.assertEqual([p.name for p in sorted(library.rglob("*.png"))], ["view_041.png", "view_042.png"])
        self.assertEqual(before, {p.relative_to(self.run): p.read_bytes() for p in self.run.rglob("*") if p.is_file()})

    def test_failed_or_replay_import_does_not_publish_a_library(self):
        (self.run / "images" / "view_042.png").unlink()
        with self.assertRaises(FileNotFoundError):
            import_run(self.run, root=self.libraries)
        self.assertFalse(list(self.libraries.iterdir()))
        self.write("summary.json", dict(self.summary, backend="Isaac RTX replay"))
        with self.assertRaises(ValueError):
            import_run(self.run, root=self.libraries)
        self.assertFalse(list(self.libraries.iterdir()))

    def test_renamed_duplicate_and_unrelated_same_basename(self):
        library = create_library(self.libraries, condition_metadata("isaac-live", "696"))
        restored = shutil.copytree(self.run, self.run.with_name("restored"))
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda path: import_run(path, library=library), (self.run, restored)))
        self.assertEqual(library_info(library)["batch_count"], 1)
        other = shutil.copytree(self.run, self.run.parent / "other_station" / self.run.name)
        Image.new("RGB", IMAGE_SIZE, (0, 17, 0)).save(other / "images" / "view_041.png")
        import_run(other, library=library)
        self.assertEqual(library_info(library)["batch_count"], 2)
        self.assertEqual(len(load_snapshot(library)["samples"]), 4)

    def test_existing_folder_named_import_recognizes_renamed_copy(self):
        library = create_library(self.libraries, condition_metadata("isaac-live", "696"))
        samples = _legacy_samples(self.run, self.summary)
        old_id = append_batch(library, self.run, samples=samples)
        renamed = self.run.rename(self.run.with_name("backup"))
        import_run(renamed, library=library)
        self.assertEqual(load_snapshot(library)["batch_ids"], [old_id])

    def test_current_capture_preserves_hardware_and_batch_identity(self):
        condition = dict(condition_metadata("live-camera", "696"), camera="RealSense 0123",
                         lens="固定焦距镜头", note="补光灯 A")
        self.write("summary.json", dict(self.summary, backend="Live camera", quality_condition=condition,
                                        quality_library_batch="original_batch"))
        library = import_run(self.run, root=self.libraries)
        self.run = self.run.rename(self.run.with_name("restored_copy"))
        import_run(self.run, library=library)
        self.assertEqual(library_info(library)["condition"], condition)
        self.assertEqual(load_snapshot(library)["batch_ids"], ["original_batch"])
