"""Discrete next-view training environment using the pinhole image backend.

reset(seed=...) returns (observation, info). step(view_id) returns
(observation, reward, terminated, truncated, info). True in action_mask
marks a valid candidate. Every action consumes one frame of the budget.
The initial five acquisitions are included in the budget.

The example reward is improvement in log1p of leave-one-acquired-view-out
reprojection RMS, clipped at 20 px, less a 0.01 per-view acquisition cost.
A detection failure costs a further 1.0. Held-out experiment frames and
simulator ground truth appear only in the separate experiment evaluation.
"""
import numpy as np

from .experiment import BOOTSTRAP, CameraSource, DEFAULT_DATA, Episode, fit, reprojection_rmse
from .vision import IMAGE_SIZE


def _cv_error(observations):
    """Cross-validated RMS over acquired corners, limited to the reward scale."""
    cap_px = 20.0
    if len(observations) < 4:
        return cap_px
    squared_error = 0.0
    corners = 0
    for i, held in enumerate(observations):
        try:
            x, y = fit(observations[:i] + observations[i + 1:])
        except ValueError:
            return cap_px
        rms = reprojection_rmse([held], x, y)
        if rms is None or not np.isfinite(rms):
            return cap_px
        squared_error += rms**2 * len(held.corner_ids)
        corners += len(held.corner_ids)
    return min(cap_px, float(np.sqrt(squared_error / corners)))


class HandEyeEnv:
    """No Gym dependency. Fixed-size float features and Boolean action/corner masks.

    candidates[view_id] contains the 7 joint positions (radians) and the first
    three rows of the known base-from-gripper transform (row-major, metres).
    pixels[view_id, charuco_id] is normalized by image width and height.
    estimates[0:2] are the current gripper-from-camera and base-from-board
    transforms (3×4), with zeros until an estimate exists.
    """
    def __init__(self, budget=12, scene_seed=None, *, robot_version=None):
        self.budget = budget
        self.scene_seed = scene_seed
        self.robot_version = robot_version
        self._episode = None

    def reset(self, *, seed=None):
        generator = np.random.default_rng(seed)
        scene_seed = self.scene_seed if self.scene_seed is not None else int(generator.integers(2**31))
        split_seed = int(generator.integers(2**31))
        source = CameraSource("pinhole", DEFAULT_DATA, scene_seed, robot_version=self.robot_version)
        episode = Episode(source, self.budget, split_seed)
        self._episode = episode
        self._features = np.zeros((len(source.views), 19), np.float32)
        for candidate in episode.pool.values():
            self._features[candidate.id] = np.r_[candidate.q, candidate.T_base_gripper[:3].ravel()]
        for _ in range(BOOTSTRAP):
            episode.step(next(iter(episode.pool)))
        self._error = _cv_error(episode.observations)
        return self._observation(), dict(bootstrap=BOOTSTRAP, cv_rms_px=self._error,
                                         scene_seed=scene_seed, split_seed=split_seed)

    def _observation(self):
        episode = self._episode
        n = len(self._features)
        action_mask = np.zeros(n, bool)
        left = self.budget - len(episode.attempts)
        if left:
            action_mask[list(episode.pool)] = True
        attempted = np.zeros(n, bool)
        attempted[[a["view_id"] for a in episode.attempts]] = True
        pixels = np.zeros((n, 35, 2), np.float32)
        seen = np.zeros((n, 35), bool)
        for obs in episode.observations:
            pixels[obs.view.id, obs.corner_ids] = obs.image_points / IMAGE_SIZE
            seen[obs.view.id, obs.corner_ids] = True
        estimates = np.zeros((2, 3, 4), np.float32)
        if episode.X is not None:
            estimates[:] = [episode.X[:3], episode.Y[:3]]
        return dict(candidates=self._features.copy(), pixels=pixels, corner_mask=seen,
                    attempted=attempted, action_mask=action_mask, estimates=estimates,
                    remaining=np.asarray([left / self.budget], dtype=np.float32))

    def step(self, action):
        episode = self._episode
        if episode is None or len(episode.attempts) >= self.budget:
            raise RuntimeError("Call reset() to start an episode")
        record = episode.step(action)
        before = self._error
        if record["success"]:
            self._error = _cv_error(episode.observations)
        gain = np.log1p(before) - np.log1p(self._error)
        reward = float(gain - 0.01 - (0 if record["success"] else 1))
        done = len(episode.attempts) == self.budget
        return self._observation(), reward, done, False, dict(record, cv_rms_px=self._error)
