import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .depth_plane import fit_planes, observe_plane, plane_rmse_mm, read_plane_observations
from .test_depth_validation import fixture


class DepthPlaneCalibrationTest(unittest.TestCase):
    def test_train_only_five_views_with_a_large_unknown_camera_rotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            camera, _, original = fixture(root)
            expected = original.copy()
            expected[:3, :3] = Rotation.from_rotvec([-2.06295925, -1.65927262, .12842884]).as_matrix()
            expected[:3, 3] = [.08, -.07, .13]
            train = []
            # Change the TCP frame while preserving all optical poses and raw depth data.
            for f in camera["frames"][:5]:
                grip = np.asarray(f["T_base_gripper"]) @ original @ np.linalg.inv(expected)
                row = dict(f, T_base_gripper=grip, depth_frame_metadata=[])
                train.append(observe_plane(row, [np.load(root / p) for p in row["depth_files"]], camera))
            with self.assertRaisesRegex(ValueError, "至少需要 5"):
                fit_planes(train[:4])
            x, scale, geometry = fit_planes(train)
            np.testing.assert_allclose(x, expected, rtol=0, atol=1e-9)
            self.assertAlmostEqual(scale, 1 / 1.001, places=10)
            np.testing.assert_allclose(geometry["normal_base"], [0, 0, 1], atol=1e-9)
            self.assertAlmostEqual(geometry["offset_base_m"], .85, places=10)
            self.assertIsNone(plane_rmse_mm([], x, scale, geometry))

    def test_heldout_score_depends_on_plane_offset_and_tilt_without_refitting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            measured, _, _ = fixture(root)
            planes, diagnostics = read_plane_observations(measured, root)
            self.assertTrue(all(d["used"] for d in diagnostics))
            x, scale, geometry = fit_planes(planes[:8])
            holdout = planes[8:]
            self.assertLess(plane_rmse_mm(holdout, x, scale, geometry), 1e-5)
            normal = np.array(geometry["normal_base"])
            changed = []
            expected_ss = 0.
            for j, p in enumerate(holdout):
                # Move this view by j mm and add a 2 mm RMS spread along the fixed base normal.
                camera_normal = (p.T_base_gripper @ x)[:3, :3].T @ normal
                center = p.centroid_camera + (j * .001 / scale) * camera_normal
                covariance = p.covariance_camera + (.002 / scale)**2 * np.outer(camera_normal, camera_normal)
                count = 11 * (j + 1)
                changed.append(replace(p, centroid_camera=center, covariance_camera=covariance, pixel_count=count))
                expected_ss += count * (j**2 + 2**2)
            expected = np.sqrt(expected_ss / sum(p.pixel_count for p in changed))
            self.assertAlmostEqual(plane_rmse_mm(changed, x, scale, geometry), expected, places=7)


if __name__ == "__main__":
    unittest.main()
