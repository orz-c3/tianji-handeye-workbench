"""Matched-grid ablation of the upstream DVQF score with the unchanged CVG25 estimator."""
import numpy as np

from .dvqf import score_dvqf
from .vision import IMAGE_SIZE, K


def select_grid_view(candidates, observations, X, Y, reference):
    views = sorted(candidates, key=lambda view: view.id)
    posed = [obs for obs in observations if obs.T_camera_board is not None]
    decision = dict(selection_phase="fallback", dvqf_score=None, predicted_gain=None,
                    historical_board_poses=len(posed), candidate_scores=[])
    if len(posed) < 2 or Y is None:
        return views[0].id, decision
    base_camera = np.stack([v.T_base_gripper @ X for v in views])
    camera_base = np.linalg.inv(base_camera)
    centers = (camera_base @ np.r_[reference, 1])[:, :3]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (centers @ K.T)[:, :2] / centers[:, 2:3]
    width, height = IMAGE_SIZE
    visible = ((centers[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] <= width - 1)
               & (uv[:, 1] >= 0) & (uv[:, 1] <= height - 1))
    indices = np.flatnonzero(visible)
    if not len(indices):
        return views[0].id, decision
    # Convert each common, already reachable TCP command into a board-relative
    # candidate using only the current fit. Execute the original command so the
    # replayed images remain exactly paired between the three grid methods.
    scores, spreads, penalties, _ = score_dvqf(camera_base[indices] @ Y, posed, X)
    best = int(np.argmax(scores))
    decision.update(selection_phase="dvqf_grid", dvqf_score=float(scores[best]),
                    candidate_scores=[dict(view_id=views[i].id, dvqf_score=float(score),
                                           spread=float(spread), proximity_penalty=float(penalty))
                                      for i, score, spread, penalty in zip(indices, scores, spreads, penalties)])
    return views[indices[best]].id, decision
