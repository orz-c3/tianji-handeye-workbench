"""Online RGB-D view selection for CVG25's known, stationary reference point."""

import numpy as np

from .vision import IMAGE_SIZE


# Fixed design assumptions for planning. Pixels and raw axial depth have different units.
PIXEL_SIGMA_PX = 0.5
DEPTH_SIGMA_M = 0.001
_OBSERVATION_SIGMAS = np.array([PIXEL_SIGMA_PX, PIXEL_SIGMA_PX, DEPTH_SIGMA_M])


def _reference_in_tcp(view, reference):
    pose = view.T_base_gripper
    return pose[:3, :3].T @ (reference - pose[:3, 3])


def _linearize(point_tcp, X, scale, K):
    """Return h=(u,v,z_raw) and dh/d(local translation,rotation,log scale).

    The perturbation is applied on the right of T_tcp_camera. In the camera
    frame this gives dp/dt = -I and dp/dtheta = [p]_x for the fixed point.
    """
    point = X[:3, :3].T @ (point_tcp - X[:3, 3])
    x, y, z = point
    if not np.isfinite(point).all() or z <= 1e-8:
        return None, None
    uv = (K @ point)[:2] / z
    raw_depth = z / scale
    prediction = np.array([*uv, raw_depth])
    camera_derivative = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    image_derivative = np.empty((3, 3))
    image_derivative[:2] = (K[:2] - uv[:, None] * K[2]) / z
    image_derivative[2] = [0., 0., 1. / scale]
    jacobian = np.zeros((3, 7))
    jacobian[:, :3] = -image_derivative
    jacobian[:, 3:6] = image_derivative @ camera_derivative
    jacobian[2, 6] = -raw_depth
    return prediction, jacobian


def select_rgbd_view(candidates, observations, X, scale, base_reference, K):
    """Choose a view from remaining commands using only already-acquired observations.

    Scores are local Gaussian joint entropy reductions in nats. Initialization and
    fallback return the first remaining canonical grid ID, so all 48 stay reachable.
    """
    views = sorted(candidates, key=lambda candidate: candidate.id)
    if not views:
        raise ValueError("No remaining CVG25 grid views")
    rows = [dict(view_id=int(v.id), predicted_gain=None) for v in views]
    decision = dict(selection_phase="initialization", predicted_gain=None, candidate_scores=rows)
    first = rows[0]["view_id"]
    if X is None or scale is None or len(observations) < 3:
        return first, decision
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive finite estimated depth scale")

    reference = np.asarray(base_reference, dtype=float)
    tool_points = np.stack([_reference_in_tcp(o.view, reference) for o in observations])
    decision["selection_phase"] = "fallback"
    history = []
    for point in tool_points:
        _, jacobian = _linearize(point, X, scale, K)
        if jacobian is None:
            return first, decision
        history.append(jacobian / _OBSERVATION_SIGMAS[:, None])
    history = np.vstack(history)
    # QR avoids squaring the condition number of the historical Jacobian.
    # Historical information is R.T @ R in the same local frame as every candidate.
    _, factor = np.linalg.qr(history, mode="reduced")
    if np.linalg.matrix_rank(factor) < 7:
        return first, decision

    width, height = IMAGE_SIZE
    for view, row in zip(views, rows):
        prediction, jacobian = _linearize(_reference_in_tcp(view, reference), X, scale, K)
        if prediction is None:
            continue
        u, v, raw_depth = prediction
        row.update(predicted_pixel=[float(u), float(v)], predicted_depth_m=float(raw_depth))
        if not (0 <= u <= width - 1 and 0 <= v <= height - 1):
            continue
        whitened = jacobian / _OBSERVATION_SIGMAS[:, None]
        # Matrix determinant lemma: det(F + J.T J) / det(F) = det(I + J F^-1 J.T).
        whitened_history_coords = np.linalg.solve(factor.T, whitened.T)
        update = np.eye(3) + whitened_history_coords.T @ whitened_history_coords
        gain = np.log(np.diag(np.linalg.cholesky(update))).sum()
        row["predicted_gain"] = float(gain)

    scored = [row for row in rows if row["predicted_gain"] is not None]
    if not scored:
        return first, decision
    maximum = max(row["predicted_gain"] for row in scored)
    best = next(row for row in scored if maximum - row["predicted_gain"] <= 1e-12)
    decision.update(selection_phase="information_gain", predicted_gain=best["predicted_gain"])
    return best["view_id"], decision
