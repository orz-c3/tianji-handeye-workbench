"""Verify actual render steps, shared observation reuse, and both paired capture paths."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from .capture_cvg25_pairs import capture_round
from .capture_selected import RoundCamera
from .isaac_scene import IsaacCamera


class BurstCaptureTest(unittest.TestCase):
    def sensor(self):
        sensor = IsaacCamera(depth=True)
        sensor.stage = sensor.links = sensor.flange = object()
        sensor.app = Mock()
        sensor.rep = SimpleNamespace(orchestrator=Mock())
        sensor.annotator = Mock()
        sensor.depth_annotator = Mock()
        sensor.annotator.get_data.side_effect = lambda: np.full(
            (480, 640, 3), sensor.rep.orchestrator.step.call_count, np.uint8)
        sensor.depth_annotator.get_data.side_effect = lambda: np.full(
            (480, 640), sensor.rep.orchestrator.step.call_count, np.float32)
        sensor.robot = SimpleNamespace(flange=lambda q: np.eye(4))
        sensor._world = lambda unused: np.eye(4)
        sensor.truth = lambda: (np.eye(4), np.eye(4))
        sensor.camera = SimpleNamespace(GetPath=lambda: "/wrist")
        return sensor

    def test_selected_reuses_the_original_entire_burst(self):
        with tempfile.TemporaryDirectory() as tmp, patch("handeye.isaac_scene.apply_pose") as move, \
                contextlib.redirect_stdout(io.StringIO()):
            sensor = self.sensor()
            path = Path(tmp)/"captures"
            bank = RoundCamera(sensor, path, 7, ["random", "depth_plane"], 8, 2, 5)
            view_id = bank.holdouts[0]
            row = bank.rows[view_id]
            def view(r):
                return SimpleNamespace(id=r["id"], q=np.asarray(r["q"]), T_base_gripper=np.asarray(r["T_base_gripper"]))
            image, _ = bank.acquire_depth_view(view(row), 5)
            cached_image, _ = bank.acquire_depth_view(view(row), 5)
            self.assertEqual(move.call_count, 1)
            self.assertEqual(sensor.rep.orchestrator.step.call_count, 5)
            np.testing.assert_array_equal(image, cached_image)
            self.assertEqual(int(image[0,0,0]), 1)
            self.assertEqual([int(d[0,0]) for d in bank.last_validation_depths], list(range(1, 6)))
            self.assertEqual(row["depth"], row["depth_frames"][0])
            self.assertEqual(len(set(row["depth_frames"])), 5)
            self.assertEqual([d["render_sequence"] for d in row["depth_frame_metadata"]], list(range(1, 6)))
            self.assertEqual(row["depth_frame_metadata"], list(bank.last_validation_depth_metadata))
            train = next(r for r in bank.rows.values() if r["role"] == "arm")
            train_rgb, _ = bank.acquire_depth_view(view(train), 5)
            self.assertEqual(sensor.rep.orchestrator.step.call_count, 10)
            self.assertEqual(move.call_count, 2)
            self.assertEqual([d["render_sequence"] for d in train["depth_frame_metadata"]], list(range(6, 11)))
            reused, _ = bank.acquire_view(view(train))
            np.testing.assert_array_equal(reused, train_rgb)
            self.assertEqual(move.call_count, 2)
            self.assertEqual(bank.last_validation_depths, ())
            self.assertIsNone(bank.last_depth)
            self.assertEqual(bank.capture_order, [view_id, train["id"]])

    def test_visual_only_works_with_depth_disabled(self):
        with tempfile.TemporaryDirectory() as tmp, patch("handeye.isaac_scene.apply_pose"), \
                contextlib.redirect_stdout(io.StringIO()):
            sensor = self.sensor()
            sensor.depth_enabled = False
            bank = RoundCamera(sensor, Path(tmp)/"bank", 7, ["crv_board_pose"], 8, 2, 5)
            for row in (next(r for r in bank.rows.values() if r["role"] == "arm"), bank.rows[bank.holdouts[0]]):
                bank.acquire(row["q"])
                self.assertIsNone(bank.last_depth)
                self.assertNotIn("depth", row)
            sensor.depth_annotator.get_data.assert_not_called()
            self.assertEqual(list(bank.directory.glob("*.npy")), [])

    def test_full_grid_single_and_burst_capture(self):
        for count in (1, 3):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as tmp, \
                    patch("handeye.isaac_scene.apply_pose") as move, contextlib.redirect_stdout(io.StringIO()):
                sensor = self.sensor()
                grid = [SimpleNamespace(id=1000, q=np.zeros(7))]
                robot = SimpleNamespace(candidates=lambda count,seed: [np.full(7,i+1.) for i in range(count)])
                directory = Path(tmp)
                capture_round(sensor, grid, robot, 7, directory, validation_budget=2, validation_depth_frames=count)
                manifest = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["validation_depth_frames"], count)
                self.assertEqual(sensor.rep.orchestrator.step.call_count, 1 + 2*count)
                self.assertEqual(move.call_count, 3)
                sequence = []
                rows = {r["id"]:r for r in manifest["views"]}
                for view in manifest["holdout_ids"]:
                    row = rows[view]
                    self.assertEqual(row["depth_frames"][0], row["depth"])
                    self.assertEqual(len(row["depth_frames"]), count)
                    for name, meta in zip(row["depth_frames"],row["depth_frame_metadata"],strict=True):
                        self.assertEqual(np.load(directory/name, allow_pickle=False)[0,0],meta["render_sequence"])
                        self.assertTrue(meta["stationary"] and meta["synchronized"])
                        sequence.append(meta["render_sequence"])
                self.assertEqual(sequence,list(range(2,2+2*count)))
                self.assertNotIn("depth_frames",rows[1000])

    def test_grid_rgbd_solver_uses_only_rgb_for_heldout_images(self):
        with tempfile.TemporaryDirectory() as tmp, patch("handeye.isaac_scene.apply_pose"), \
                contextlib.redirect_stdout(io.StringIO()):
            sensor = self.sensor()
            grid = [SimpleNamespace(id=1000, q=np.zeros(7))]
            robot = SimpleNamespace(candidates=lambda count,seed: [np.full(7,i+1.) for i in range(count)])
            directory = Path(tmp)
            capture_round(sensor, grid, robot, 7, directory, validation_budget=2, rgb_validation=True)
            manifest = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["validation_depth_frames"], 0)
            for row in manifest["views"]:
                self.assertEqual("depth" in row, row["role"] == "grid")
            self.assertEqual(sensor.depth_annotator.get_data.call_count, 1)
            self.assertEqual(sensor.rep.orchestrator.step.call_count, 3)


if __name__ == "__main__":
    unittest.main()
