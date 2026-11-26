"""Tianji ChArUco adaptation of the upstream depth2 real-camera observation path."""
import numpy as np

from .policies import Observation
from .vision import K, board_from_corners, detect_corners


def measure_dvqf(view, image, depth, phase):
    obj, uv, ids = detect_corners(image)
    initial_pose = view.id == 10000
    if not initial_pose:
        if depth is None or depth.shape != image.shape[:2]:
            raise ValueError("DVQF 需要与图像同步的轴向深度图")
        cols, rows = np.rint(uv).astype(int).T
        values = depth[rows, cols]
        usable = np.isfinite(values) & (values > 0)
        if np.count_nonzero(usable) < 10:
            raise ValueError("DVQF 可用深度角点少于 10 个")
        obj, uv, ids = obj[usable], uv[usable], ids[usable]
    if phase != "initialization" or initial_pose:
        observed = board_from_corners(obj, uv, ids)
        return Observation(view, observed.T_camera_board, obj, uv, ids, observed.reprojection_rmse_px)

    # For the rotated initialization frames the upstream depth2 entry fits
    # the board plane in camera space, then aligns its known 3D corner layout.
    rays = np.linalg.solve(K, np.column_stack((uv, np.ones(len(uv)))).T).T
    xyz = rays * values[usable, None]
    plane_inputs = np.column_stack((xyz[:, :2], np.ones(len(xyz))))
    plane, _, rank, _ = np.linalg.lstsq(plane_inputs, xyz[:, 2], rcond=None)
    if rank < 3 or np.linalg.matrix_rank(obj - obj.mean(axis=0)) < 2:
        raise ValueError("DVQF 深度角点不足以估计标定板平面")
    xyz[:, 2] = plane_inputs @ plane
    obj_center, cam_center = obj.mean(axis=0), xyz.mean(axis=0)
    u, _, vt = np.linalg.svd((xyz - cam_center).T @ (obj - obj_center))
    u[:, -1] *= np.linalg.det(u @ vt)
    pose = np.eye(4)
    pose[:3, :3] = u @ vt
    pose[:3, 3] = cam_center - pose[:3, :3] @ obj_center
    return Observation(view, pose, obj, uv, ids, None)
