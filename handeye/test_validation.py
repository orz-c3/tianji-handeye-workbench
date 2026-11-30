import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .experiment import CameraSource, Episode, evaluate_checkpoints, run, write_json
from .policies import Candidate, Observation
from .vision import K


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class ValidationSelectionTest(unittest.TestCase):
    def test_replay_without_extrinsic_truth_and_reproduce_winner(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            directory = Path(tmp)
            args = SimpleNamespace(method="crv_board_pose", backend="pinhole", budget=36, validation_budget=12,
                                   seed=7, scene_seed=7, comparison=True, dataset=None, output=directory)
            original = run(args)
            summary = read(original / "summary.json")
            layout = CameraSource("pinhole", directory, 7, comparison=True, validation_budget=12)
            captured = {entry["id"] for entry in read(original / "actions.json")}
            self.assertEqual(len(captured), 36)
            self.assertTrue(captured.isdisjoint(summary["heldout_ids"]))
            records = []
            for view in layout.views:
                item = dict(id=view.id, q=view.q.tolist(), T_base_gripper=view.T_base_gripper.tolist())
                if view.id in summary["heldout_ids"]:
                    item["image"] = f"validation_images/view_{view.id:03d}.png"
                elif view.id in captured:
                    item["image"] = f"images/view_{view.id:03d}.png"
                records.append(item)
            manifest = dict(**layout.model.metadata(), acquisition="method_comparison",
                            source="recorded-camera", holdout_ids=summary["heldout_ids"], views=records)
            write_json(original / "manifest.json", manifest)
            args.backend, args.dataset = "replay", original
            replay = run(args)
            replay_summary = read(replay / "summary.json")
            selected = read(replay / "selected_calibration.json")
            self.assertEqual(replay_summary["selection"], selected)
            final_fit = read(replay / "calibration.json")
            self.assertEqual(final_fit["T_gripper_camera"], replay_summary["T_gripper_camera"])
            self.assertEqual(final_fit["attempt"], read(replay / "checkpoints.json")[-1]["attempt"])
            self.assertIsNone(selected["translation_mm"])
            self.assertIsNone(selected["rotation_deg"])
            for key in ("attempt", "T_gripper_camera", "T_base_board", "heldout_rmse_px"):
                self.assertEqual(summary["selection"][key], selected[key])
            with (replay / "curve.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            updated = [row for row in rows if row["fit_updated"] == "True" and row["heldout_rmse_px"]]
            self.assertEqual(selected["attempt"], int(min(updated, key=lambda r: float(r["heldout_rmse_px"]))["attempt"]))
            measured = read(replay / "validation_measurements.json")
            self.assertEqual(len(measured["frames"]), 12)
            self.assertTrue(all(frame["depth_files"] == [] and frame["recorded_depth_frames"] == 0
                                for frame in measured["frames"]))
            self.assertFalse(any((replay / "validation_images").glob("*.npy")))
            self.assertFalse((replay / "depth_validation.json").exists())
            self.assertNotIn("depth_validation", replay_summary)
            for folder in (original, replay):
                self.assertFalse((folder / "rgb_consistency.json").exists())
                self.assertNotIn("rgb_consistency", read(folder / "summary.json"))
            self.assertEqual(set(rows[0]), {"attempt", "view_id", "success", "fit_updated",
                                            "corners", "reason", "planning_ms", "selection_phase",
                                            "heldout_rmse_px", "translation_mm", "rotation_deg"})
            self.assertTrue(all(not r["translation_mm"] and not r["rotation_deg"] for r in rows))
            for metric in ("translation_mm", "rotation_deg", "heldout_rmse_px"):
                self.assertIsNotNone(summary[metric])
            x = np.asarray(selected["T_gripper_camera"])
            y = np.asarray(selected["T_base_board"])
            residuals = []
            for frame in measured["frames"]:
                self.assertTrue((replay / frame["image"]).is_file())
                if frame["success"]:
                    t = np.linalg.solve(frame["T_base_gripper"] @ x, y)
                    points = np.asarray(frame["object_points"]) @ t[:3, :3].T + t[:3, 3]
                    projected = points @ np.asarray(measured["K"]).T
                    residuals.extend(projected[:, :2] / projected[:, 2:] - frame["image_points"])
            score = np.sqrt(np.sum(np.square(residuals)) / len(residuals))
            self.assertAlmostEqual(score, selected["heldout_rmse_px"], places=10)
            sub = CameraSource("replay", original, 7, validation_budget=4)
            smaller = Episode(sub, 36, 7)
            self.assertEqual([v.id for v in smaller.test], summary["heldout_ids"][:4])
            self.assertTrue(set(summary["heldout_ids"]).isdisjoint(smaller.pool))
            with self.assertRaises(ValueError):
                CameraSource("replay", original, 7, validation_budget=13)

            # Even when the bank also has a depth file, RGB methods never read it.
            np.save(original / "depth.npy", np.ones((480, 640), dtype=np.float32))
            for item in records:
                if "image" in item:
                    item["depth"] = "depth.npy"
            manifest.update(depth_type="distance_to_image_plane", depth_unit="m")
            write_json(original / "manifest.json", manifest)
            args.validation_depth_frames = 5
            with patch.object(np, "load", side_effect=AssertionError("RGB replay read a depth image")):
                rgb = run(args)
            self.assertFalse((rgb / "depth_validation.json").exists())
            self.assertFalse(any(rgb.rglob("*.npy")))
            self.assertEqual(read(rgb / "selected_calibration.json"), selected)

    def test_depth_plane_legacy_single_exposure_no_truth_and_independent_holdouts(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            directory = Path(tmp)
            args = SimpleNamespace(method="depth_plane", backend="pinhole", budget=12, validation_budget=6,
                                   validation_depth_frames=1, seed=7, scene_seed=7, comparison=True,
                                   dataset=None, output=directory)
            original = run(args)
            # Rebuild a real-camera style single-exposure manifest without a surveyed
            # board position, simulator installation transform, or multi-frame entries.
            layout = CameraSource("pinhole", directory, 7, comparison=True, validation_budget=6)
            val = read(original / "validation_measurements.json")["frames"]
            train = read(original / "plane_observations.json")["training"]
            frames = {f["id"]: f for f in [*train, *val]}
            heldout = [f["id"] for f in val]
            records = []
            for v in layout.views:
                item = dict(id=v.id, q=v.q.tolist(), T_base_gripper=v.T_base_gripper.tolist())
                if v.id in frames:
                    f = frames[v.id]
                    image = f["image"] if v.id in heldout else f"images/view_{v.id:03d}.png"
                    item.update(image=image, depth=f["depth_files"][0], T_measured=f["T_base_gripper"])
                records.append(item)
            write_json(original / "manifest.json", dict(**layout.model.metadata(), acquisition="method_comparison",
                       source="recorded-camera", holdout_ids=heldout, views=records, depth_unit="m",
                       depth_type="distance_to_image_plane", rgb_depth_registered=True, depth_synchronized=True))
            self.assertFalse((original / "truth.json").exists())
            args.backend, args.dataset, args.validation_depth_frames = "replay", original, 5
            baseline = run(args)
            fitted = read(baseline / "calibration.json")
            report = read(baseline / "summary.json")
            metrics = report["depth_plane"]
            self.assertEqual(fitted["T_gripper_camera"], report["T_gripper_camera"])
            self.assertGreaterEqual(len(fitted["training_ids"]), 5)
            self.assertTrue(set(fitted["training_ids"]).isdisjoint(heldout))
            self.assertIsNone(report["translation_mm"])
            self.assertIsNone(report["rotation_deg"])
            self.assertIsNotNone(report["heldout_rmse_px"])
            self.assertNotIn("heldout_plane_rmse_mm", metrics)
            baseline_diagnostics = read(baseline / "plane_observations.json")
            self.assertNotIn("validation", baseline_diagnostics)
            saved = baseline_diagnostics["training"] + read(baseline / "validation_measurements.json")["frames"]
            for f in saved:
                self.assertEqual(f["requested_depth_frames"], 5)
                self.assertEqual(f["recorded_depth_frames"], 1)
                self.assertEqual(len(f["depth_files"]), 1)
                self.assertEqual((baseline / f["depth_files"][0]).read_bytes(),
                                 (original / frames[f["id"]]["depth_files"][0]).read_bytes())
            self.assertEqual(len(list(baseline.rglob("*.npy"))), len(saved))

            # Modify only held-out depths: move the board observations 5 mm away
            # along each optical ray and truncate one previously usable depth file.
            altered_view = val[0]["id"]
            for f in val:
                path = original / f["depth_files"][0]
                if f["id"] == altered_view:
                    path.write_bytes(b"")
                else:
                    data = np.load(path)
                    data[np.isfinite(data) & (data > 0)] += .005
                    np.save(path, data)
            changed = run(args)
            self.assertEqual(read(changed / "calibration.json"), fitted)
            changed_report = read(changed / "summary.json")
            for key in ("heldout_rmse_px", "translation_mm", "rotation_deg"):
                self.assertEqual(changed_report[key], report[key])
            self.assertEqual(changed_report["depth_plane"]["heldout_depth_frames"], metrics["heldout_depth_frames"] - 1)
            altered = next(d for d in read(changed / "validation_measurements.json")["frames"] if d["id"] == altered_view)
            self.assertTrue(altered["depth_capture_error"])

    def test_missing_validation_repeated_fits_and_exact_ties(self):
        view = Candidate(8, np.zeros(7), np.eye(4))
        obs = Observation(view, None, np.array([[0., 0., 1.]]), K[:2, 2][None, :], np.array([0]), None)
        identity = np.eye(4)
        rows = [dict(attempt=i, view_id=i, success=updated, fit_updated=updated)
                for i, updated in enumerate([True, False, True], start=1)]
        episode = SimpleNamespace(attempts=rows, estimates=[(identity, identity)] * 3, solver="cvg25",
                                  depth_fits=[(1.1, None), (1.1, None), (1.2, None)],
                                  source=SimpleNamespace(truth=None, grid_views=[]))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            selected = evaluate_checkpoints(episode, [obs], folder)
            self.assertEqual(selected["attempt"], 1)
            self.assertEqual(selected["depth_scale"], 1.1)
            self.assertNotIn("registration_rmse_m", selected)
            self.assertEqual([s["attempt"] for s in read(folder / "checkpoints.json")], [1, 3])
            self.assertIsNone(evaluate_checkpoints(episode, [], folder))
            self.assertIsNone(read(folder / "selected_calibration.json"))


if __name__ == "__main__":
    unittest.main()
