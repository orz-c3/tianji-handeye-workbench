"""RGB-D eye-in-hand registration from cvg25/hand-eye_calibration (MIT).

Adapted from Carlos Vélez García's calibrate.py at commit
0352691baa1dc232feb22fdd20426db0a1c58106. See third_party/cvg25/LICENSE.
https://github.com/cvg25/hand-eye_calibration/blob/0352691baa1dc232feb22fdd20426db0a1c58106/calibrate.py
"""

import numpy as np


def fit_rgbd(gripper_poses, pixels, depths_m, base_reference, K):
    """Return (T_tcp_camera, depth_scale, registration_rmse_m).

    Each T_base_tcp is paired with the undistorted pixel (u, v) of a single
    known, stationary reference point and its measured optical-axis depth in
    metres. base_reference holds that point in the robot base frame. Multiply
    measured depths by the returned depth_scale to get corrected depths.
    """
    from scipy.optimize import minimize

    poses = np.asarray(gripper_poses, dtype=float)
    pixels = np.asarray(pixels, dtype=float)
    depths = np.asarray(depths_m, dtype=float)
    reference = np.asarray(base_reference, dtype=float).ravel()
    intrinsics = np.asarray(K, dtype=float)

    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < 3:
        raise ValueError("RGB-D registration requires at least three 4×4 TCP poses")
    n = len(poses)
    if pixels.shape != (n, 2) or depths.shape not in ((n,), (n, 1)):
        raise ValueError("Each TCP pose requires one reference pixel and one depth")
    if reference.shape == (4,) and np.isclose(reference[3], 1.0):
        reference = reference[:3]
    if reference.shape != (3,) or intrinsics.shape != (3, 3):
        raise ValueError("Expected a fixed 3D base reference and a 3×3 camera matrix")
    if not all(np.isfinite(v).all() for v in (poses, pixels, depths, reference, intrinsics)):
        raise ValueError("RGB-D registration inputs must be finite")
    if np.any(depths <= 0):
        raise ValueError("RGB-D registration requires positive optical-axis depths")
    if (min(intrinsics[0, 0], intrinsics[1, 1]) <= 0 or not np.isclose(intrinsics[1, 0], 0)
            or not np.allclose(intrinsics[2], [0, 0, 1])):
        raise ValueError("Expected pinhole intrinsics with positive focal lengths")

    base_rotations = poses[:, :3, :3]
    if (not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(base_rotations.transpose(0, 2, 1) @ base_rotations,
                               np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(base_rotations), 1.0, atol=1e-5)):
        raise ValueError("Expected rigid T_base_tcp poses")

    tool_points = np.einsum("nji,nj->ni", base_rotations, reference - poses[:, :3, 3])
    homogeneous_pixels = np.column_stack((pixels, np.ones(n)))
    rays = np.linalg.solve(intrinsics, homogeneous_pixels.T).T
    camera_points = rays * depths.reshape(n, 1)
    tool_mean = tool_points.mean(axis=0)
    camera_mean = camera_points.mean(axis=0)
    tool_centered = tool_points - tool_mean
    camera_centered = camera_points - camera_mean

    cross_covariance = tool_centered.T @ camera_centered
    singular = np.linalg.svd(cross_covariance, compute_uv=False)
    if singular[1] <= max(1e-14 * n, 1e-10 * singular[0]):
        raise ValueError("Choose views yielding at least three non-collinear RGB-D correspondences")

    # Upstream fits TCP -> camera for each trial scale, then inverts the best fit.
    def register(scale):
        u, _, vt = np.linalg.svd(scale * cross_covariance)
        if np.linalg.det(vt.T @ u.T) < 0:
            vt[-1] *= -1
        rotation = vt.T @ u.T
        translation = scale * camera_mean - rotation @ tool_mean
        residuals = tool_centered @ rotation.T - scale * camera_centered
        rmse = float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1))))
        return rotation, translation, rmse

    def registration_error(trial):
        return register(trial[0])[2]

    result = minimize(registration_error, x0=[1.0], method="Nelder-Mead")
    if not result.success:
        raise ValueError(f"RGB-D depth-scale optimization failed: {result.message}")
    depth_scale = float(result.x[0])
    if not np.isfinite(depth_scale) or depth_scale <= 0:
        raise ValueError("RGB-D registration could not determine a positive depth scale")
    rotation, translation, rmse = register(depth_scale)
    pose = np.eye(4)
    pose[:3, :3] = rotation.T
    pose[:3, 3] = -rotation.T @ translation
    return pose, depth_scale, rmse
