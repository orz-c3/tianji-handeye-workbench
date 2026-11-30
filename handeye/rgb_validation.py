"""Score hand–eye fits by repeatability of a fixed board on independent RGB observations."""
import numpy as np
from scipy.spatial.transform import Rotation

from .vision import BOARD_SIZE_M


def _rigid_pose(value):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        return None
    rotation = matrix[:3, :3]
    if (not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
            or np.linalg.det(rotation) < 0.99999):
        return None
    return matrix


def evaluate_rgb_consistency(tested, checkpoints):
    """Compare held-out estimates of board centre and orientation in robot base coordinates.

    Each unordered pair of distinct usable views contributes equally to both RMS scores.
    Distances measure board repeatability; absolute hand–eye error requires external metrology.
    """
    grips, boards, ids = [], [], set()
    for observation in tested:
        grip = _rigid_pose(observation.view.T_base_gripper)
        board = _rigid_pose(observation.T_camera_board)
        if grip is None or board is None or observation.view.id in ids:
            continue
        if any(np.allclose(grip, saved, atol=1e-8, rtol=0) for saved in grips):
            continue
        ids.add(observation.view.id)
        grips.append(grip)
        boards.append(board)

    first, second = np.triu_indices(len(grips), k=1)
    scores = []
    best = dict(translation=None, rotation=None)
    result = dict(status="unavailable", reason=None, valid_views=len(grips), pairs=len(first),
                  checkpoints=scores, recommendations=best)
    if len(grips) < 3:
        result["reason"] = "固定板一致性验证至少需要三个独立且可测量板位姿的验证视点"
        return result
    grips, boards = np.stack(grips), np.stack(boards)
    relative = grips[0, :3, :3].T @ grips[1:, :3, :3]
    axes = Rotation.from_matrix(relative).as_rotvec()
    # As in the RGB hand–eye solver, two independent wrist rotation axes are needed
    # to distinguish all three components of the installation translation.
    if np.linalg.svd(axes, compute_uv=False)[1] < 1e-4:
        result["reason"] = "验证手腕转动需要覆盖至少两个独立轴才能比较完整手眼解"
        return result

    centre = np.array([BOARD_SIZE_M[0] / 2, BOARD_SIZE_M[1] / 2, 0., 1.])
    for checkpoint in checkpoints:
        if not checkpoint.get("fit_updated", True):
            continue
        extrinsic = _rigid_pose(checkpoint.get("T_gripper_camera"))
        if extrinsic is None:
            continue
        board_in_base = grips @ extrinsic @ boards
        positions = (board_in_base @ centre)[:, :3]
        distances_sq = np.sum((positions[first] - positions[second]) ** 2, axis=1)
        rotations = Rotation.from_matrix(board_in_base[:, :3, :3])
        angles = (rotations[first].inv() * rotations[second]).magnitude()
        scores.append(dict(attempt=int(checkpoint["attempt"]), view_id=checkpoint.get("view_id"),
                           rgb_board_translation_rms_mm=float(1000 * np.sqrt(np.mean(distances_sq))),
                           rgb_board_rotation_rms_deg=float(np.rad2deg(np.sqrt(np.mean(angles ** 2))))))

    if scores:
        result["status"] = "ok"
        for component, metric in (("translation", "rgb_board_translation_rms_mm"),
                                  ("rotation", "rgb_board_rotation_rms_deg")):
            best[component] = min(scores, key=lambda row: (row[metric], row["attempt"]))
    else:
        result["reason"] = "没有可评估的有效累计手眼解"
    return result
