import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .depth_validation import evaluate_depth_validation
from .vision import pose_error


def fixture(directory):
    """An unknown fixed plane seen by a moving camera, plus independent training checkpoints."""
    size = (52, 40)
    k = np.array([[100, 0, 25], [0, 100, 19], [0, 0, 1]], float)
    x0 = np.eye(4)
    x0[:3, :3] = Rotation.from_euler("xyz", [.04, .12, -.08]).as_matrix()
    x0[:3, 3] = [.03, -.04, .09]
    grid_y, grid_x = np.indices(size[::-1])
    rays = np.dstack((grid_x, grid_y, np.ones(size[::-1]))) @ np.linalg.inv(k).T
    frames = []
    rng = np.random.default_rng(232)
    for i in range(12):
        g = np.eye(4)
        g[:3, :3] = Rotation.from_rotvec(rng.uniform(-.4, .4, 3)).as_matrix()
        g[:3, 3] = rng.uniform(-.15, .15, 3)
        camera = g @ x0
        depth = (.85 - camera[2, 3]) / (rays @ camera[2, :3])
        files = [f"{i}_a.npy", f"{i}_b.npy"]
        # Symmetric exposure-dependent offsets cancel in the per-pixel mean.
        for file, offset in zip(files, [-.0001, .0001]):
            data = depth*1.001 + offset
            data[12, 12], data[15, 15], data[18, 18] = np.nan, -1., np.inf
            np.save(directory / file, data)
        corners = [[5., 4.], [44., 4.], [44., 34.], [5., 34.]]
        meta = [dict(render_sequence=i*2+j, monotonic_ns=178000+i*200+j*50, T_measured=g.tolist(),
                     stationary=True, synchronized=True) for j in range(2)]
        frames.append(dict(id=i, success=True, depth_files=files, depth_frame_metadata=meta, image_points=corners,
                           T_base_gripper=g.tolist()))
    a, b = x0.copy(), x0.copy()
    a[:3, :3] = Rotation.from_rotvec([.01, 0, 0]).as_matrix() @ x0[:3, :3]
    b[0, 3] += .01
    fits = [dict(attempt=3, view_id=13, T_gripper_camera=a.tolist()),
            dict(attempt=4, view_id=14, T_gripper_camera=b.tolist()),
            dict(attempt=5, view_id=15, T_gripper_camera=x0.tolist(), fit_updated=False)]
    return dict(K=k.tolist(), image_size=list(size), frames=frames, depth_type="distance_to_image_plane",
                depth_unit="m", distortion_coefficients=[]), fits, x0


class DepthValidationTest(unittest.TestCase):
    def test_no_truth_scale_temporal_mean_and_distinct_recommendations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validation, fits, truth = fixture(root)
            result = evaluate_depth_validation(validation, fits, root)
            self.assertEqual(result["status"], "ok", result["reason"])
            self.assertIsNone(result["oracle"])
            self.assertEqual(result["valid_views"], 12)
            self.assertAlmostEqual(result["depth_scale"], 1/1.001, places=10)
            self.assertLess(pose_error(np.array(result["T_gripper_camera_reference"]), truth)[0], 1e-7)
            self.assertEqual(result["recommendations"]["translation"]["attempt"], 3)
            self.assertEqual(result["recommendations"]["rotation"]["attempt"], 4)
            self.assertEqual(len(result["checkpoints"]), 2)
            for diag in result["views"]:
                self.assertEqual(diag["valid_depth_frames"], 2)
                self.assertAlmostEqual(diag["frame_offset_rms_mm"], .1, places=8)
            rerun = evaluate_depth_validation(validation, fits, root, truth=np.eye(4))
            self.assertEqual(rerun["recommendations"], result["recommendations"])
            self.assertEqual(rerun["depth_scale"], result["depth_scale"])
            self.assertIsNotNone(rerun["oracle"])
            json.dumps(rerun, allow_nan=False)

    def test_failed_rgbd_keeps_oracle_and_reports_invalid_synchronization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validation, fits, truth = fixture(root)
            for f in validation["frames"]:
                f["depth_frame_metadata"][1]["render_sequence"] = f["depth_frame_metadata"][0]["render_sequence"]
            result = evaluate_depth_validation(validation, fits, root, truth=truth)
            self.assertEqual(result["status"], "unavailable")
            self.assertEqual(result["valid_views"], 0)
            self.assertIn("乱序", result["views"][0]["reason"])
            self.assertIsNone(result["recommendations"]["translation"])
            self.assertEqual(result["oracle"]["rotation"]["attempt"], 4)
            first = copy.deepcopy(validation["frames"][0])
            first.pop("depth_frame_metadata")
            validation["frames"] = [first.copy() for _ in range(8)]
            same_pose = evaluate_depth_validation(validation, fits, root, truth=truth)
            self.assertEqual(same_pose["status"], "unavailable")
            self.assertIn("激励", same_pose["reason"])

    def test_strict_positive_finite_temporal_mean_with_missing_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validation, fits, _ = fixture(root)
            for f in validation["frames"]:
                a, b = [root / path for path in f["depth_files"]]
                left, right = np.load(a), np.load(b)
                # Every sampled pixel is valid in exactly one exposure.
                with np.errstate(invalid="ignore"):
                    clean = (left+right)/2
                left = clean.copy()
                left[::2] = np.nan
                right = clean.copy()
                right[1::2] = 0
                np.save(a, left)
                np.save(b, right)
            result = evaluate_depth_validation(validation, fits, root)
            self.assertEqual(result["status"], "ok")
            self.assertAlmostEqual(result["depth_scale"], 1/1.001, places=10)
            self.assertTrue(all(r["mean_frames_per_valid_pixel"] == 1 for r in result["views"]))
            self.assertTrue(all(r["frame_offset_rms_mm"] is None for r in result["views"]))

    def test_frozen_replay_if_workspace_has_recording(self):
        trial = Path(__file__).resolve().parents[1] / "results/tianji/scale_board_test_20261130"
        if not (trial/"records.json").exists():
            self.skipTest("The three-fixture Isaac regression recording is unavailable")
        frozen = json.loads((trial/"records.json").read_text(encoding="utf-8"))
        for seed in (62001, 62009, 62017):
            run = next((trial/"runs"/f"seed_{seed}").iterdir())
            capture = trial/"captures"/f"seed_{seed}"
            validate = json.loads((run/"validation_measurements.json").read_text(encoding="utf-8"))
            bank = json.loads((capture/"manifest.json").read_text(encoding="utf-8"))
            fits = json.loads((run/"checkpoints.json").read_text(encoding="utf-8"))
            validate.update(depth_unit=bank["depth_unit"], depth_type=bank["depth_type"])
            paths = {v["id"]:v["depth"] for v in bank["views"] if "depth" in v}
            for f in validate["frames"]:
                f["depth_files"] = [paths[f["id"]]]
            expected_seed = next(v for v in frozen["seeds"] if v["seed"] == seed)
            expected = next(v["corrected"] for v in expected_seed["conditions"] if v["condition"] == "original")
            result = evaluate_depth_validation(validate, fits, capture)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["valid_views"], len(expected_seed["frames"]))
            self.assertAlmostEqual(result["depth_scale"], expected["scale"], places=7)
            self.assertEqual([result["recommendations"][c]["attempt"] for c in ("translation","rotation")],
                             expected["pick_attempts"])
            np.testing.assert_allclose(result["T_gripper_camera_reference"], expected["X_ref"], rtol=0, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
