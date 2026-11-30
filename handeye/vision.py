"""Eye-in-hand measurements in metres. T_parent_child maps child to parent."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import os
import sys

import numpy as np

try:
    import cv2
except ModuleNotFoundError as exc:
    if exc.name != "cv2":
        raise
    sim_root = Path(os.environ.get("ISAAC_SIM_PATH", "D:/Isaac/Sim"))
    bundle = sim_root / "exts" / "omni.pip.compute" / "pip_prebundle"
    if not (bundle / "cv2").is_dir():
        raise ImportError("Install opencv-contrib-python>=4.8 to use the camera pipeline.") from exc
    sys.path.append(str(bundle))
    import cv2

IMAGE_SIZE = (640, 480)
K = np.array([[575.0, 0.0, 319.5], [0.0, 575.0, 239.5], [0.0, 0.0, 1.0]])
SQUARE_M = 0.025
MARKER_M = 0.018
BOARD_SIZE_M = (8 * SQUARE_M, 6 * SQUARE_M)
# The middle of the 7 x 5 internal ChArUco intersections (row-major IDs).
BOARD_CENTER_ID = 17


@lru_cache(maxsize=1)
def _board():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.CharucoBoard((8, 6), SQUARE_M, MARKER_M, dictionary)


@lru_cache(maxsize=1)
def board_texture():
    """800×600 grayscale pattern. Origin upper left, x right, y down, z into board."""
    image = _board().generateImage((800, 600), marginSize=0)
    image.setflags(write=False)
    return image


def render_board(T_camera_board, rng=None):
    """Pinhole rasterization with optional reproducible exposure jitter and pixel noise."""
    texture = board_texture()
    width, height = BOARD_SIZE_M
    vertices = np.array([[0, 0, 0], [width, 0, 0], [width, height, 0], [0, height, 0]])
    pose = np.asarray(T_camera_board, dtype=float)
    camera_points = vertices @ pose[:3, :3].T + pose[:3, 3]
    if np.min(camera_points[:, 2]) <= 0 or pose[:3, 2] @ pose[:3, 3] <= 0:
        return np.full(IMAGE_SIZE[::-1], 160, dtype=np.uint8)
    uvw = camera_points @ K.T
    dst = uvw[:, :2] / uvw[:, 2:]
    w_px, h_px = texture.shape[::-1]
    # Outer edges lie half a pixel beyond the first and last pixel centres.
    src = np.float32([[0, 0], [w_px, 0], [w_px, h_px], [0, h_px]]) - 0.5
    warp = cv2.getPerspectiveTransform(src, np.float32(2 * dst + 0.5))
    highres = cv2.warpPerspective(texture, warp, (2 * IMAGE_SIZE[0], 2 * IMAGE_SIZE[1]),
                                  flags=cv2.INTER_LINEAR, borderValue=160)
    image = cv2.resize(highres, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    if rng is not None:
        image = cv2.GaussianBlur(image, (3, 3), float(rng.uniform(0.35, 0.7)))
        brightness = rng.uniform(-8, 8)
        image = image * rng.uniform(0.91, 1.04) + brightness + rng.normal(0, 1.8, image.shape)
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def render_board_depth(T_camera_board):
    """Optical-axis depth of the finite pinhole target, in metres."""
    rotation, origin = T_camera_board[:3, :3], T_camera_board[:3, 3]
    rows, cols = np.ogrid[:IMAGE_SIZE[1], :IMAGE_SIZE[0]]
    rx = (cols - K[0, 2]) / K[0, 0]
    ry = (rows - K[1, 2]) / K[1, 1]
    normal = rotation[:, 2]
    denominator = normal[0] * rx + normal[1] * ry + normal[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (normal @ origin) / denominator
        axes = [z * (a[0] * rx + a[1] * ry + a[2]) - a @ origin for a in rotation.T[:2]]
    x, y = axes
    on_board = (z > 0) & (x >= 0) & (x <= BOARD_SIZE_M[0]) & (y >= 0) & (y <= BOARD_SIZE_M[1])
    return np.where(on_board, z, np.nan).astype(np.float32)


@dataclass(frozen=True)
class Detection:
    T_camera_board: np.ndarray
    object_points: np.ndarray
    image_points: np.ndarray
    corner_ids: np.ndarray
    reprojection_rmse_px: float


def detect_corners(image, *, image_size=IMAGE_SIZE):
    """Return identified ChArUco object points, subpixel observations and IDs."""
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.shape[:2] != tuple(image_size[::-1]):
        raise ValueError(f"Expected a {image_size[0]}×{image_size[1]} uint8 image matching K")
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    board = _board()
    detector = cv2.aruco.CharucoDetector(board)
    corners, ids, _, _ = detector.detectBoard(np.ascontiguousarray(image))
    if ids is None:
        ids = np.empty((0, 1), np.int32)
        corners = np.empty((0, 2), np.float64)
    ids = ids.ravel()
    obj = np.ascontiguousarray(board.getChessboardCorners()[ids], dtype=np.float64)
    uv = np.ascontiguousarray(corners.reshape(-1, 2), dtype=np.float64)
    return obj, uv, ids


def board_from_corners(obj, uv, ids, *, camera_matrix=K, distortion=None):
    if len(ids) < 6 or _board().checkCharucoCornersCollinear(ids):
        raise ValueError("Fewer than six usable ChArUco corners or collinear detections")
    distortion = np.asarray(distortion, dtype=float) if distortion is not None and len(distortion) else None
    ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, uv, camera_matrix, distortion, flags=cv2.SOLVEPNP_IPPE)
    best = None
    if ok:
        for rvec, tvec in zip(rvecs, tvecs):
            rvec, tvec = cv2.solvePnPRefineLM(obj, uv, camera_matrix, distortion, rvec.copy(), tvec.copy())
            rotation = cv2.Rodrigues(rvec)[0]
            depth = (obj @ rotation.T + tvec.ravel())[:, 2]
            if depth.min() <= 0 or rotation[:, 2] @ tvec.ravel() <= 0:
                continue
            projection = cv2.projectPoints(obj, rvec, tvec, camera_matrix, distortion)[0].reshape(-1, 2)
            rmse = float(np.sqrt(np.mean(np.sum((uv - projection)**2, axis=1))))
            if best is None or rmse < best.reprojection_rmse_px:
                pose = np.eye(4)
                pose[:3, :3], pose[:3, 3] = rotation, tvec.ravel()
                best = Detection(pose, obj, uv, ids, rmse)
    if best is None or best.reprojection_rmse_px > 2.0:
        raise ValueError("No front-facing planar PnP solution with reprojection RMS below 2 px")
    return best


def detect_board(image):
    """Estimate board pose from identifiable corners in a gray, RGB or RGBA frame."""
    return board_from_corners(*detect_corners(image))


def estimate_handeye(T_base_gripper_seq, T_camera_board_seq):
    """Park-Martin eye-in-hand estimate of T_gripper_camera from paired poses."""
    grips = np.asarray(T_base_gripper_seq, dtype=float)
    boards = np.asarray(T_camera_board_seq, dtype=float)
    if (grips.ndim != 3 or grips.shape[1:] != (4, 4) or grips.shape != boards.shape
            or len(grips) < 3 or not np.isfinite(grips).all() or not np.isfinite(boards).all()):
        raise ValueError("Calibration requires at least three finite paired 4×4 poses")
    axes = [cv2.Rodrigues(grips[0, :3, :3].T @ r)[0].ravel() for r in grips[1:, :3, :3]]
    if np.linalg.svd(axes, compute_uv=False)[1] < 1e-4:
        raise ValueError("Choose rotations about at least two independent axes")
    rotation, translation = cv2.calibrateHandEye(
        list(grips[:, :3, :3]), list(grips[:, :3, 3]),
        list(boards[:, :3, :3]), list(boards[:, :3, 3]), method=cv2.CALIB_HAND_EYE_PARK)
    if not np.isfinite(rotation).all() or not np.isfinite(translation).all() or np.linalg.det(rotation) < 0.99:
        raise ValueError("Hand-eye estimate is degenerate")
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, translation.ravel()
    return pose


def pose_error(estimate, truth):
    """Return translation error in millimetres and rotation error in degrees."""
    estimate, truth = np.asarray(estimate), np.asarray(truth)
    delta = truth[:3, :3].T @ estimate[:3, :3]
    angle = np.arccos(np.clip((np.trace(delta) - 1) * 0.5, -1.0, 1.0))
    dist = np.linalg.norm(estimate[:3, 3] - truth[:3, 3])
    return float(1000 * dist), float(np.rad2deg(angle))
