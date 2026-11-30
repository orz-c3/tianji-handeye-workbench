import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .policies import Candidate, Observation
from .rgb_validation import evaluate_rgb_consistency
from .vision import BOARD_SIZE_M


def pose(euler_deg, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    matrix[:3, 3] = translation
    return matrix


def observations(grips, board_in_base, handeye):
    return [Observation(Candidate(i, np.zeros(7), g), np.linalg.solve(g @ handeye, y),
                        np.empty((0, 3)), np.empty((0, 2)), np.empty(0), None)
            for i, (g, y) in enumerate(zip(grips, board_in_base, strict=True))]


def checkpoint(attempt, transform):
    return dict(attempt=attempt, view_id=100 + attempt, T_gripper_camera=transform)


class RGBValidationTest(unittest.TestCase):
    def setUp(self):
        self.grips = [pose([0, 0, 0], [.3, -.1, .3]), pose([37, -5, 2], [.28, .15, .31]),
                      pose([1, 44, 2], [.35, .12, .2])]
        self.handeye = pose([-8, -12, 75], [.015, -.105, .085])
        self.board = pose([15, 80, 67], [1.17, .37, .73])

    def test_unknown_board_and_fixed_board_pose_select_correct_metric_separately(self):
        views = observations(self.grips, [self.board] * 3, self.handeye)
        miss_translation = self.handeye @ pose([0, 0, 0], [.3, -.2, .1])
        small_rotation = self.handeye @ pose([.03, 0, 0], [0, 0, 0])
        scored = evaluate_rgb_consistency(views, [checkpoint(9, miss_translation), checkpoint(8, small_rotation),
                                                  dict(checkpoint(10, self.handeye), fit_updated=False)])
        self.assertEqual(scored["status"], "ok")
        self.assertEqual(scored["pairs"], 3)
        self.assertEqual(len(scored["checkpoints"]), 2)
        self.assertEqual(scored["recommendations"]["translation"]["attempt"], 8)
        self.assertEqual(scored["recommendations"]["rotation"]["attempt"], 9)
        tied = evaluate_rgb_consistency(views, [checkpoint(9, self.handeye), checkpoint(7, self.handeye)])
        for choice in tied["recommendations"].values():
            self.assertEqual(choice["attempt"], 7)
            self.assertLess(choice["rgb_board_translation_rms_mm"], 1e-9)
            self.assertLess(choice["rgb_board_rotation_rms_deg"], 1e-10)

    def test_pair_rms_uses_board_center_and_geodesic_angles(self):
        # Rotate the board 179 degrees about its centre in one synthetic view.
        # Its origin moves much farther than the independently introduced 4 mm shift.
        centre = np.array([BOARD_SIZE_M[0] / 2, BOARD_SIZE_M[1] / 2, 0.])
        moved = pose([0, 0, 179], [0, 0, 0])
        moved[:3, 3] = centre - moved[:3, :3] @ centre + np.array([0., 0., .004])
        views = observations(self.grips, [self.board, self.board, self.board @ moved], self.handeye)
        scores = evaluate_rgb_consistency(views, [checkpoint(6, self.handeye)])["checkpoints"][0]
        self.assertAlmostEqual(scores["rgb_board_rotation_rms_deg"], 179 * np.sqrt(2 / 3), places=10)
        self.assertAlmostEqual(scores["rgb_board_translation_rms_mm"], 4 * np.sqrt(2 / 3), places=10)

    def test_missing_poses_duplicate_tcp_and_unobservable_motion(self):
        grips = [pose([0, 0, angle], [.3, .1, .2]) for angle in [0, 18, 39]]
        views = observations(grips, [self.board] * 3, self.handeye)
        fits = [checkpoint(7, self.handeye)]
        deduped = evaluate_rgb_consistency(views[:2] + [views[0]], fits)
        self.assertEqual((deduped["status"], deduped["valid_views"]), ("unavailable", 2))
        self.assertEqual(evaluate_rgb_consistency(views, fits)["status"], "unavailable")
        enough = observations(self.grips, [self.board] * 3, self.handeye)
        result = evaluate_rgb_consistency(enough, [checkpoint(8, np.full((4, 4), np.nan))])
        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["recommendations"]["translation"])
