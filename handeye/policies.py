"""Inputs a next-view policy can inspect before acquiring the next image."""
from dataclasses import dataclass
import numpy as np

from .vision import K, IMAGE_SIZE


@dataclass(frozen=True)
class Candidate:
    id: int
    q: np.ndarray
    T_base_gripper: np.ndarray


@dataclass(frozen=True)
class Observation:
    view: Candidate
    T_camera_board: np.ndarray | None
    object_points: np.ndarray
    image_points: np.ndarray
    corner_ids: np.ndarray
    reprojection_rmse_px: float | None
    reference_pixel: np.ndarray | None = None
    reference_depth_m: float | None = None
    corner_weights: np.ndarray | None = None


@dataclass(frozen=True)
class State:
    observations: tuple
    candidates: tuple
    T_gripper_camera: np.ndarray
    T_base_board: np.ndarray | None
    remaining_budget: int


def random_view(state, rng):
    return state.candidates[rng.integers(len(state.candidates))].id


def diverse_view(state, rng):
    """Maximize minimum flange pose distance to successful views."""
    history = np.stack([o.view.T_base_gripper for o in state.observations])
    def distance(view):
        pose = view.T_base_gripper
        trace = np.einsum("ij,kij->k", pose[:3, :3], history[:, :3, :3])
        angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
        offset = np.linalg.norm(pose[:3, 3] - history[:, :3, 3], axis=1)
        return np.min(np.hypot(angle, offset / 0.30))
    return max(state.candidates, key=distance).id


def project(T_base_gripper, X, Y, points):
    T = np.linalg.inv(T_base_gripper @ X) @ Y
    p = points @ T[:3, :3].T + T[:3, 3]
    z = p[:, 2]
    uvw = p @ K.T
    return uvw[:, :2] / np.maximum(z[:, None], 1e-9), z


def _perturbations(eps):
    shifts = []
    for axis in range(3):
        e = np.eye(4)
        e[axis, 3] = eps
        shifts.append(e)
    for axis in range(3):
        e = np.eye(4)
        j, k = (axis + 1) % 3, (axis + 2) % 3
        e[j, j] = e[k, k] = np.cos(eps)
        e[k, j], e[j, k] = np.sin(eps), -np.sin(eps)
        shifts.append(e)
    return shifts


def information_view(state, rng):
    """Local D-optimal design with the fixed board pose as nuisance parameters."""
    X, Y = state.T_gripper_camera, state.T_base_board
    eps = 1e-5
    shifts = _perturbations(eps)
    def information(pose, points, predict):
        uv, z = project(pose, X, Y, points)
        if predict:
            inside = (z > 0) & (uv > 4).all(axis=1) & (uv < np.array(IMAGE_SIZE) - 5).all(axis=1)
            points, uv = points[inside], uv[inside]
        if len(points) < 4:
            return np.zeros((12, 12))
        columns = []
        for x, y in [(X @ d, Y) for d in shifts] + [(X, Y @ d) for d in shifts]:
            perturbed, _ = project(pose, x, y, points)
            columns.append(((perturbed - uv) / eps).ravel())
        J = np.column_stack(columns)
        return J.T @ J

    H = np.eye(12) * 1e-6
    for o in state.observations:
        H += information(o.view.T_base_gripper, o.object_points, False)
    # Known internal chess intersections on the 8 x 6 ChArUco target.
    points = np.array([[x * .025, y * .025, 0] for y in range(1, 6) for x in range(1, 8)])
    def score(view):
        F = H + information(view.T_base_gripper, points, True)
        return np.linalg.slogdet(F)[1] - np.linalg.slogdet(F[6:, 6:])[1]
    return max(state.candidates, key=score).id
