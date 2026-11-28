"""Select translated and rotated wrist poses using the visible ChArUco intersections."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .cvg25_nbv import PIXEL_SIGMA_PX
from .vision import BOARD_SIZE_M, IMAGE_SIZE, _board


def _bootstrap(views, observations):
    rows = []
    history = np.asarray([o.view.T_base_gripper for o in observations])
    if len(history):
        first_rotation = history[0, :3, :3]
        axes = Rotation.from_matrix(first_rotation.T @ history[:, :3, :3]).as_rotvec()
    for view in views:
        pose = view.T_base_gripper
        excitation = distance = 0.0
        if len(history):
            axis = Rotation.from_matrix(first_rotation.T @ pose[:3, :3]).as_rotvec()
            # A first rotation creates a baseline; the next must excite a second axis.
            singular = np.linalg.svd(np.vstack((axes, axis)), compute_uv=False)
            excitation = singular[min(len(history) - 1, 1)]
            distance = np.min(np.linalg.norm(history[:, :3, 3] - pose[:3, 3], axis=1))
        rows.append(dict(view_id=int(view.id), predicted_gain=None,
                         rotation_excitation_rad=float(excitation), translation_baseline_m=float(distance),
                         geometry_score=float(excitation * (1 + distance / .30))))
    best = max(rows, key=lambda r: (r["geometry_score"], r["translation_baseline_m"]))
    return best["view_id"], dict(selection_phase="geometric_bootstrap", predicted_gain=None,
                                 candidate_scores=rows, successful_history_size=len(history))


def _skew(points):
    """Batched matrices satisfying skew(p) @ v == cross(p, v)."""
    return np.cross(points[:, None, :], np.eye(3)).transpose(0, 2, 1)


def _projection(camera_board, points, K):
    xyz = points @ camera_board[:3, :3].T + camera_board[:3, 3]
    uvw = xyz @ K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = uvw[:, :2] / uvw[:, 2:3]
    return xyz, uv


def _information(camera_board, points, xyz, uv, K):
    # Right-local perturbations of X=T_tcp_camera and Y=T_base_board.
    # X moves the camera, while Y moves all known board points together.
    rotation = camera_board[:3, :3]
    jac = np.empty((len(points), 3, 12))
    jac[:, :, :3] = -np.eye(3)
    jac[:, :, 3:6] = _skew(xyz)
    jac[:, :, 6:9] = rotation
    jac[:, :, 9:] = -rotation @ _skew(points)
    d_pixel = (K[:2] - uv[:, :, None] * K[2]) / xyz[:, 2, None, None]
    pixel_jac = (d_pixel @ jac / PIXEL_SIGMA_PX).reshape(-1, 12)
    return pixel_jac.T @ pixel_jac


def _marginal_logdet(info):
    # log det of the Schur complement after marginalizing the unknown board pose.
    return np.linalg.slogdet(info)[1] - np.linalg.slogdet(info[6:, 6:])[1]


def refine(observations, X, Y, K):
    """Jointly fit the two rigid poses to measured image corners, initialized by Park/PnP."""
    if X is None or Y is None or len(observations) < 3:
        return X, Y
    grips = np.stack([o.view.T_base_gripper for o in observations])
    axes = Rotation.from_matrix(grips[0, :3, :3].T @ grips[1:, :3, :3]).as_rotvec()
    if np.linalg.svd(axes, compute_uv=False)[1] < 1e-4:
        return X, Y
    points = np.concatenate([o.object_points for o in observations])
    measured = np.concatenate([o.image_points for o in observations])
    frame = np.repeat(np.arange(len(grips)), [len(o.object_points) for o in observations])
    residual_scale = None
    if any(o.corner_weights is not None for o in observations):
        weights = [o.corner_weights if o.corner_weights is not None else np.ones(len(o.image_points))
                   for o in observations]
        residual_scale = np.sqrt(np.concatenate(weights))[:, None]
    if len(points) < 6 or not (np.isfinite(points).all() and np.isfinite(measured).all()):
        return X, Y

    def updated(initial, correction):
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_rotvec(correction[3:]).as_matrix()
        matrix[:3, 3] = correction[:3]
        return initial @ matrix

    def evaluate(correction):
        camera = updated(X, correction[:6])
        board = updated(Y, correction[6:])
        camera_board = np.linalg.solve(grips @ camera, np.broadcast_to(board, grips.shape))
        xyz = np.einsum("nij,nj->ni", camera_board[frame, :3, :3], points) + camera_board[frame, :3, 3]
        uvw = xyz @ K.T
        residual = uvw[:, :2] / np.maximum(uvw[:, 2:3], 1e-8) - measured
        if residual_scale is not None:
            residual = residual * residual_scale
        front = np.einsum("ni,ni->n", camera_board[:, :3, 2], camera_board[:, :3, 3])
        valid = bool((xyz[:, 2] > 1e-8).all() and (front > 0).all())
        return residual.ravel(), valid

    initial = np.zeros(12)
    residual, valid = evaluate(initial)
    if not valid or not np.isfinite(residual).all():
        return X, Y
    try:
        solution = least_squares(lambda step: evaluate(step)[0], initial, method="lm", max_nfev=120)
    except (ValueError, np.linalg.LinAlgError):
        return X, Y
    if not solution.success or not np.isfinite(solution.x).all():
        return X, Y
    fitted, valid = evaluate(solution.x)
    if valid and np.dot(fitted, fitted) < np.dot(residual, residual):
        return updated(X, solution.x[:6]), updated(Y, solution.x[6:])
    return X, Y


def choose(candidates, observations, X, Y, K):
    """Choose among unattempted wrist commands. Bootstrap uses the supplied pre-screened pool."""
    views = sorted(candidates, key=lambda v: v.id)
    if not views:
        raise ValueError("No unattempted multi-orientation wrist poses")
    if X is None or Y is None or len(observations) < 3:
        return _bootstrap(views, observations)

    history = np.eye(12) * 1e-6
    for obs in observations:
        camera_board = np.linalg.solve(obs.view.T_base_gripper @ X, Y)
        xyz, uv = _projection(camera_board, obs.object_points, K)
        positive = xyz[:, 2] > 1e-8
        history += _information(camera_board, obs.object_points[positive], xyz[positive], uv[positive], K)

    before = _marginal_logdet(history)
    points = _board().getChessboardCorners().astype(float)
    w, h = BOARD_SIZE_M
    outline = np.array([[0., 0., 0.], [w, 0., 0.], [w, h, 0.], [0., h, 0.]])
    last_pixel = np.asarray(IMAGE_SIZE) - 1
    rows = []
    for view in views:
        camera_board = np.linalg.solve(view.T_base_gripper @ X, Y)
        xyz, uv = _projection(camera_board, points, K)
        in_frame = ((xyz[:, 2] > 1e-8) & np.all(uv >= 4, axis=1) & np.all(uv <= last_pixel - 4, axis=1))
        outer_xyz, outer_uv = _projection(camera_board, outline, K)
        margin = (float(np.minimum(outer_uv, last_pixel - outer_uv).min())
                  if (outer_xyz[:, 2] > 1e-8).all() else None)
        row = dict(view_id=int(view.id), predicted_gain=None, predicted_visible_corners=int(in_frame.sum()),
                   board_margin_px=margin)
        rows.append(row)
        if camera_board[:3, 2] @ camera_board[:3, 3] <= 0:
            continue
        subset = points[in_frame]
        if len(subset) < 6 or np.linalg.matrix_rank(subset[:, :2] - subset[:, :2].mean(axis=0)) < 2:
            continue
        added = _information(camera_board, subset, xyz[in_frame], uv[in_frame], K)
        row["predicted_gain"] = float(0.5 * (_marginal_logdet(history + added) - before))
    eligible = [r for r in rows if r["predicted_gain"] is not None]
    if not eligible:
        view_id, decision = _bootstrap(views, observations)
        decision.update(selection_phase="fallback", fallback_reason="no predicted multi-corner pose",
                        candidate_scores=rows)
        return view_id, decision
    best = max(eligible, key=lambda r: r["predicted_gain"])
    return best["view_id"], dict(selection_phase="information_gain", predicted_gain=best["predicted_gain"],
                                 predicted_visible_corners=best["predicted_visible_corners"],
                                 board_margin_px=best["board_margin_px"], candidate_scores=rows)
