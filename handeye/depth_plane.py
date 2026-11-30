"""Calibrate a wrist camera using registered axial depth, known wrist poses and an unknown fixed plane."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .vision import cv2, pose_error


@dataclass(frozen=True)
class PlaneObservation:
    """Statistics of the depth samples from one view in its optical camera coordinates."""
    view_id: int | None
    T_base_gripper: np.ndarray
    centroid_camera: np.ndarray
    normal_camera: np.ndarray
    covariance_camera: np.ndarray
    pixel_count: int


def _pose(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(matrix[:3, :3]) < 0.99999):
        raise ValueError("缺少有效的 4×4 刚体位姿")
    return matrix


def _camera(validation):
    if validation.get("depth_type") != "distance_to_image_plane" or validation.get("depth_unit") != "m":
        raise ValueError("需要以米为单位的轴向深度图")
    if any(validation.get(key) is False for key in ("rgb_depth_registered", "depth_synchronized")):
        raise ValueError("RGB 与深度图须配准并同步")
    k = np.asarray(validation.get("K"), dtype=float)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
            or not np.allclose(k[2], [0, 0, 1])):
        raise ValueError("相机内参无效")
    dims = validation.get("image_size", [])
    if len(dims) != 2 or any(int(d) != d or d < 1 for d in dims):
        raise ValueError("缺少配准图像的宽和高")
    distortion = np.asarray(validation.get("distortion_coefficients", []), dtype=float).ravel()
    if distortion.size not in (0, 4, 5, 8, 12, 14) or not np.isfinite(distortion).all():
        raise ValueError("相机畸变系数无效")
    return k, (int(dims[1]), int(dims[0])), distortion


def _check_metadata(frame, grip, count):
    metadata = frame.get("depth_frame_metadata") or []
    if metadata and len(metadata) != count:
        raise ValueError("深度帧与元数据数量不一致")
    for item in [frame, *metadata]:
        if any(item.get(k) is False for k in ("stationary", "synchronized", "depth_synchronized", "rgb_depth_registered")):
            raise ValueError("深度帧未经配准、同步，或曝光期间 TCP 未静止")
    for key in ("render_sequence", "monotonic_ns", "exposure_timestamp_ns"):
        stamps = [item.get(key) for item in metadata]
        if stamps and any(t is not None for t in stamps):
            if any(t is None or not np.isfinite(t) for t in stamps) or any(b <= a for a, b in zip(stamps, stamps[1:])):
                raise ValueError("深度帧序号或时间戳重复、缺失或乱序")
    for item in metadata:
        value = item.get("T_measured", item.get("T_base_gripper"))
        if value is not None:
            shift, angle = pose_error(_pose(value), grip)
            if shift > 0.1 or angle > 0.02:
                raise ValueError("静止采集期间 TCP 漂移超过 0.1 mm 或 0.02°")
    return "metadata" if metadata else "not_recorded"


def observe_plane(frame, depths, camera, *, diagnostics=None):
    """Summarize measured depth points for a stationary TCP pose, retaining their first two moments."""
    diag = diagnostics if diagnostics is not None else {}
    if isinstance(depths, np.ndarray) and depths.ndim == 2:
        depths = (depths,)
    if not isinstance(depths, (tuple, list)):
        depths = tuple(depths)
    diag.update(used=False, reason="", depth_frame_count=len(depths), valid_depth_frames=0,
                valid_depth_pixels=0, frame_offset_rms_mm=None, frame_offset_range_mm=None)
    if frame.get("depth_capture_error"):
        raise ValueError(str(frame["depth_capture_error"]))
    if not frame.get("depth_region_detected", frame.get("success", True)):
        raise ValueError(frame.get("reason") or "标定板角点检测失败")
    if not depths:
        raise ValueError("此视点没有深度图")
    grip = _pose(frame.get("T_base_gripper"))
    diag["metadata_status"] = _check_metadata(frame, grip, len(depths))
    k, shape, distortion = _camera(camera)
    points = np.asarray(frame.get("image_points"), dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all()
            or (points < 0).any() or (points[:, 0] >= shape[1]).any() or (points[:, 1] >= shape[0]).any()):
        raise ValueError("缺少足够的有效板内角点")
    # Use the same shrunken corner hull and 3-pixel grid as the validated reference.
    polygon = points.mean(0) + 0.8 * (points - points.mean(0))
    hull = cv2.convexHull(np.round(polygon).astype(np.int32))
    if cv2.contourArea(hull) <= 0:
        raise ValueError("角点区域共线或面积为零")
    region = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(region, hull, 1)
    y, x = np.where(region[::3, ::3])
    y, x = y * 3, x * 3
    sampled = []
    for depth in depths:
        if depth.shape != shape or depth.dtype.kind not in "fiu":
            raise ValueError("深度图分辨率或格式与相机不符")
        sampled.append(np.asarray(depth[y, x], dtype=float))
    values = np.stack(sampled)
    valid = np.isfinite(values) & (values > 0)
    counts = valid.sum(0)
    used = counts > 0
    diag.update(valid_depth_frames=int(valid.any(axis=1).sum()), valid_depth_pixels=int(used.sum()),
                sampled_roi_pixels=len(x))
    if used.sum() < 3:
        raise ValueError("板内有效深度像素少于三个")
    mean_depth = np.sum(np.where(valid, values, 0), axis=0)[used] / counts[used]
    diag["mean_frames_per_valid_pixel"] = float(counts[used].mean())
    # Paired per-pixel differences avoid turning changes in the visible ROI into apparent temporal noise.
    offsets = []
    for row, mask in zip(values[:, used], valid[:, used]):
        shared = mask & (counts[used] > 1)
        if shared.any():
            offsets.append(float(1000 * np.mean(row[shared] - mean_depth[shared])))
    if len(offsets) >= 2:
        diag["frame_offset_rms_mm"] = float(np.sqrt(np.mean(np.square(offsets))))
        diag["frame_offset_range_mm"] = float(np.ptp(offsets))
    pixels = np.column_stack((x[used], y[used])).astype(float)
    if np.any(distortion):
        rays = np.column_stack((cv2.undistortPoints(pixels[:, None], k, distortion).reshape(-1, 2), np.ones(len(pixels))))
    else:
        rays = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(k).T
    xyz = rays * mean_depth[:, None]
    mean = xyz.mean(0)
    centered = xyz - mean
    covariance = centered.T @ centered / len(xyz)
    eigen, axes = np.linalg.eigh(covariance)
    if eigen[1] <= max(1e-14, 1e-8 * eigen[-1]) or eigen[0] >= 0.25 * eigen[1]:
        raise ValueError("板内深度缺少可辨认的二维平面")
    diag.update(used=True, plane_rmse_mm=float(1000 * np.sqrt(max(0., eigen[0]))))
    normal = axes[:, 0]
    return PlaneObservation(frame.get("id"), grip, mean, normal if normal @ mean >= 0 else -normal,
                            covariance, len(xyz))


def fit_planes(planes):
    """Fit X, metric depth multiplier and fixed plane n.p = d in robot base coordinates."""
    if len(planes) < 5:
        raise ValueError(f"独立的有效平面视角只有 {len(planes)} 个，估计全局尺度至少需要 5 个")
    grips = np.stack([p.T_base_gripper for p in planes])
    means = np.stack([p.centroid_camera for p in planes])
    normals = np.stack([p.normal_camera for p in planes])
    orientations = grips[:, :3, :3]

    def base_normals(rotvec):
        return np.einsum("nij,nj->ni", orientations, normals @ Rotation.from_rotvec(rotvec).as_matrix().T)

    def residual(rotvec):
        directions = base_normals(rotvec)
        return (directions-directions.mean(0)).ravel()

    # With the common base normal eliminated, G_i R n_i is linear in the nine
    # entries of R. Project its least-squares initialization onto SO(3), so a
    # camera mounted far from the wrist axes needs no installation-angle prior.
    blocks = np.einsum("nij,nk->nijk", orientations, normals).reshape(-1, 3, 9)
    centered = (blocks - blocks.mean(axis=0)).reshape(-1, 9)
    _, _, right = np.linalg.svd(centered, full_matrices=False)
    linear = right[-1].reshape(3, 3)
    if np.linalg.det(linear) < 0:
        linear = -linear
    u, _, vt = np.linalg.svd(linear)
    u[:, -1] *= np.linalg.det(u @ vt)
    initial = Rotation.from_matrix(u @ vt).as_rotvec()
    fit = least_squares(residual, initial, ftol=1e-13, xtol=1e-13, gtol=1e-13)
    rotational = np.linalg.svd(fit.jac, compute_uv=False)
    if not fit.success or rotational[-1] <= max(1e-6, rotational[0] * 1e-6):
        raise ValueError("手腕转动激励不足，无法独立估计手眼旋转")
    rotation = Rotation.from_rotvec(fit.x).as_matrix()
    normal = base_normals(fit.x).mean(0)
    if np.linalg.norm(normal) < 1e-8:
        raise ValueError("各视图不支持同一朝向的固定平面")
    normal /= np.linalg.norm(normal)
    projected = np.einsum("i,nij->nj", normal, orientations)
    axial = np.einsum("ni,ni->n", projected, means @ rotation.T)
    design = np.column_stack((projected, axial, -np.ones(len(axial))))
    parameters, _, rank, singular = np.linalg.lstsq(design, -grips[:, :3, 3] @ normal, rcond=None)
    if rank < 5 or singular[-1] <= singular[0] * 1e-6 or parameters[3] <= 0:
        raise ValueError("平移或视角激励不足，手眼平移和正的深度尺度无法区分")
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, parameters[:3]
    diagnostics = dict(rotation_singular_values=rotational.tolist(), metric_singular_values=singular.tolist(),
                       normal_base=normal.tolist(), offset_base_m=float(parameters[4]))
    return transform, float(parameters[3]), diagnostics


def read_plane_observations(validation, root):
    """Extract held-out per-view plane statistics, recording unavailable images or depth explicitly."""
    root = Path(root).resolve()
    _camera(validation)
    planes, views = [], []
    for frame in validation.get("frames", []):
        files = frame.get("depth_files") or ([frame["depth_file"]] if frame.get("depth_file") else [])
        diag = dict(id=frame.get("id"), used=False, reason="", depth_frame_count=len(files), valid_depth_frames=0,
                    valid_depth_pixels=0, frame_offset_rms_mm=None, frame_offset_range_mm=None)
        views.append(diag)
        try:
            if frame.get("depth_capture_error"):
                raise ValueError(str(frame["depth_capture_error"]))
            if not frame.get("depth_region_detected", frame.get("success", False)):
                raise ValueError(frame.get("reason") or "标定板角点检测失败")
            paths = [(root / name).resolve() for name in files]
            if any(not path.is_relative_to(root) for path in paths):
                raise ValueError("深度文件超出本次记录目录")
            if len(set(paths)) != len(paths):
                raise ValueError("重复的深度文件不能充当独立采样帧")
            depths = [np.load(path, allow_pickle=False, mmap_mode="r") for path in paths]
            planes.append(observe_plane(frame, depths, validation, diagnostics=diag))
        except (ValueError, TypeError, EOFError, OSError, np.linalg.LinAlgError, cv2.error) as exc:
            diag["reason"] = str(exc) or "深度文件为空或未完整写入"
    return planes, views


def plane_rmse_mm(planes, X, scale, geometry):
    """Pixel-weighted RMS distance to the plane fitted on training views, measured in millimetres."""
    if not planes:
        return None
    X = _pose(X)
    normal_base = np.asarray(geometry["normal_base"], dtype=float)
    offset = geometry["offset_base_m"]
    squared_sum = 0.
    pixel_count = 0
    for plane in planes:
        camera = plane.T_base_gripper @ X
        normal_camera = camera[:3, :3].T @ normal_base
        mean_distance = scale * (normal_camera @ plane.centroid_camera) + normal_base @ camera[:3, 3] - offset
        variance = scale**2 * (normal_camera @ plane.covariance_camera @ normal_camera)
        squared_sum += plane.pixel_count * (mean_distance**2 + max(0., variance))
        pixel_count += plane.pixel_count
    return float(1000 * np.sqrt(squared_sum / pixel_count))
