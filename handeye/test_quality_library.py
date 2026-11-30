"""Regression checks for atomic photo publication, frozen snapshots and validation isolation."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from .quality_library import append_batch, condition_metadata, create_library, library_info, load_snapshot


class QualityLibraryTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.condition = condition_metadata("pinhole", "696", note="台架 A")
        self.library = create_library(self.base, self.condition)

    def make_run(self, name):
        run = self.base / name
        (run / "images").mkdir(parents=True)
        summary = dict(budget=2, heldout_ids=[99], K=self.condition["K"], robot_version="696",
                       backend="Pinhole simulation")
        (run / "summary.json").write_text(json.dumps(summary))
        actions = [dict(id=i, T_base_gripper=[[i]]) for i in (7, 8)]
        (run / "actions.json").write_text(json.dumps(actions))
        samples = [dict(attempt=i+1, view_id=action["id"], success=i == 0, before={"p": None})
                   for i, action in enumerate(actions)]
        (run / "online_quality_samples.json").write_text(json.dumps(samples))
        for i in (7, 8, 99):
            (run / "images" / f"view_{i:03d}.png").write_bytes(bytes([i]))
        return run

    def test_concurrent_retry_and_frozen_snapshot(self):
        first = self.make_run("first")
        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(list(pool.map(lambda run: append_batch(self.library, run), [first, first])),
                             ["first", "first"])
        frozen = load_snapshot(self.library)
        self.assertEqual([s["success"] for s in frozen["samples"]], [True, False])
        self.assertEqual(len(list(self.library.rglob("*.png"))), 2)
        self.assertFalse(list(self.library.rglob("*099.png")))
        append_batch(self.library, self.make_run("second"))
        self.assertEqual(frozen["batch_ids"], ["first"])
        self.assertEqual(library_info(self.library)["frame_count"], 4)
        self.assertEqual(load_snapshot(self.library)["batch_ids"], ["first", "second"])
        (first / "images" / "view_007.png").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            append_batch(self.library, first)
        self.assertEqual(library_info(self.library)["batch_count"], 2)

    def test_missing_frame_and_validation_overlap_do_not_publish(self):
        run = self.make_run("incomplete")
        (run / "images" / "view_008.png").unlink()
        with self.assertRaises(FileNotFoundError):
            append_batch(self.library, run)
        self.assertEqual(load_snapshot(self.library)["samples"], [])
        summary = json.loads((run / "summary.json").read_text())
        summary["heldout_ids"].append(7)
        (run / "summary.json").write_text(json.dumps(summary))
        with self.assertRaises(ValueError):
            append_batch(self.library, run)
        self.assertEqual(library_info(self.library)["batch_count"], 0)

    def test_condition_compatibility(self):
        load_snapshot(self.library, condition=dict(self.condition, note="上次备注"))
        with self.assertRaisesRegex(ValueError, "分辨率"):
            load_snapshot(self.library, condition=dict(self.condition, resolution=[320, 240]))

    def test_physical_adapter_and_solver_geometry(self):
        from .quality_history import prepare_history
        device = SimpleNamespace(quality_condition={"camera": "SN-702", "lens": "6 mm", "note": "顶光"})
        condition = condition_metadata("pinhole", "696", adapter=device)
        self.assertEqual(condition["backend"], "live-camera")
        self.assertEqual((condition["camera"], condition["lens"], condition["note"]), ("SN-702", "6 mm", "顶光"))
        library = create_library(self.base, condition)
        args = SimpleNamespace(quality_library=library)
        self.assertEqual(prepare_history(args, "pinhole", "696", condition=condition)[0], library)
        with self.assertRaisesRegex(ValueError, "采集方式"):
            append_batch(library, self.make_run("simulated"))
        device.quality_condition["K"] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        with self.assertRaisesRegex(ValueError, "求解器"):
            condition_metadata("pinhole", "696", adapter=device)
