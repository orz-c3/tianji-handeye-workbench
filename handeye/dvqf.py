"""Online DVQF for a wrist camera, using T_A_B to map B coordinates into A.

The selected source is Dec-twinkle/handeye_sim at 32d081c, real-world RGB-D
entry auto_handeye_real_world_depth2.py, eye-in-hand, method 3. The source's
component standard deviations, repeated y term, weights and binary L2 penalty
are deliberately preserved. All decisions consume acquired board observations,
robot encoders, board geometry and intrinsics. Mount and board truth stay in
the simulator. The Tianji port uses ChArUco PnP and budgeted bootstrap images.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .policies import Candidate
from .vision import BOARD_SIZE_M, IMAGE_SIZE, K, SQUARE_M, cv2

DVQF_FIRST_ID = 10000
UPSTREAM_COMMIT = "32d081ca4bbdbd1fd9e0938bda8e6255778a9b96"
# Configured, reachable seed at the middle of the Tianji workstation.
START_Q = np.array([.79097270, -1.47878044, -1.01258286, -1.66313813,
                    1.53567790, .55903730, -.84230747])


def _pose(rot, translation):
    pose = np.broadcast_to(np.eye(4), (*rot.shape[:-2], 4, 4)).copy()
    pose[..., :3, :3] = rot
    pose[..., :3, 3] = translation
    return pose


def _quats(matrices):
    return Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_quat().reshape(*matrices.shape[:-2], 4)


def _aligned_mean(q):
    """Mean of quaternion components, with each sign aligned to the first frame."""
    aligned = np.where((q * q[..., :1, :]).sum(axis=-1, keepdims=True) < 0, -q, q)
    return Rotation.from_quat(aligned.mean(axis=-2)).as_matrix()


def score_dvqf(camera_board_candidates, observations, X):
    """Score T_candidate-camera_board; return totals, spreads, penalties and mean TCP targets."""
    G = np.asarray([o.view.T_base_gripper for o in observations])
    if not observations or any(o.T_camera_board is None for o in observations):
        raise ValueError("DVQF requires per-frame board poses from acquired observations")
    C = np.stack([o.T_camera_board for o in observations])
    candidates = np.asarray(camera_board_candidates, dtype=float)
    # P[v,i] = (G_i X C_i) (A_v^-1 X^-1) predicts the commanded wrist from frame i.
    predicted = (G @ X @ C)[None, ...] @ (np.linalg.inv(candidates) @ np.linalg.inv(X))[:, None, ...]
    t = predicted[..., :3, 3]
    q = _quats(predicted[..., :3, :3])
    first = q[:, :1]
    # The batched upstream scoring branch aligns signs by componentwise L1.
    flip = np.abs(q + first).sum(axis=-1) <= np.abs(q - first).sum(axis=-1)
    aligned = np.where(flip[..., None], -q, q)
    spread = aligned.std(axis=1).sum(axis=1) + t.std(axis=1) @ np.array([1., 2., 1.])
    t_mean = t.mean(axis=1)
    q_mean = aligned.mean(axis=1)
    q_mean /= np.linalg.norm(q_mean, axis=1, keepdims=True)
    q_hist = _quats(G[:, :3, :3])
    q_dist = np.minimum(np.linalg.norm(q_mean[:, None] - q_hist, axis=2),
                        np.linalg.norm(q_mean[:, None] + q_hist, axis=2))
    t_dist = np.linalg.norm(t_mean[:, None] - G[:, :3, 3], axis=2)
    penalty = -np.any((q_dist < .2) & (t_dist < .22), axis=1).astype(float)
    # get_Expect_robot_pose uses Euclidean sign alignment for the actual move.
    return 10. * spread + penalty, spread, penalty, _pose(_aligned_mean(q), t_mean)


def fit_dvqf(observations):
    """Dual-quaternion AX=XB initialization and all-pairs board-point refinement."""
    if len(observations) < 3:
        raise ValueError("DVQF requires at least three independent wrist poses")
    G = np.stack([o.view.T_base_gripper for o in observations])
    C = np.stack([o.T_camera_board for o in observations])
    axes = Rotation.from_matrix(G[0, :3, :3].T @ G[1:, :3, :3]).as_rotvec()
    if np.linalg.svd(axes, compute_uv=False)[1] < 1e-3:
        raise ValueError("DVQF requires rotations about at least two independent axes")
    # OpenCV's Daniilidis implementation supplies the dual-quaternion seed.
    rot, t = cv2.calibrateHandEye(list(G[:, :3, :3]), list(G[:, :3, 3]),
                                  list(C[:, :3, :3]), list(C[:, :3, 3]),
                                  method=cv2.CALIB_HAND_EYE_DANIILIDIS)
    if not np.isfinite(rot).all() or not np.isfinite(t).all():
        raise ValueError("Degenerate DVQF dual-quaternion initialization")
    initial = np.r_[Rotation.from_matrix(rot).as_rotvec(), t.ravel()]
    xx, yy = np.meshgrid(np.arange(1, 8) * SQUARE_M, np.arange(1, 6) * SQUARE_M)
    board_points = np.vstack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    points_in_camera = C[:, :3, :3] @ board_points + C[:, :3, 3:4]

    def residual(parameters):
        rotated = Rotation.from_rotvec(parameters[:3]).as_matrix() @ points_in_camera
        points_base = G[:, :3, :3] @ (rotated + parameters[3:, None]) + G[:, :3, 3:4]
        # The sum of all pairwise squared 3-D discrepancies equals n times
        # the squared deviations from the mean. Both have the same minimizer.
        return (points_base - points_base.mean(axis=0)).ravel()

    solution = least_squares(residual, initial, method="lm", max_nfev=100)
    if not solution.success or not np.isfinite(solution.x).all():
        raise ValueError("DVQF geometric refinement did not converge")
    X = _pose(Rotation.from_rotvec(solution.x[:3]).as_matrix(), solution.x[3:])
    boards = G @ X @ C
    Y = _pose(_aligned_mean(_quats(boards[:, :3, :3])), boards[:, :3, 3].mean(axis=0))
    return X, Y


def _board_views(initial_camera_board):
    """Four 5-cm grids at 0.4, 0.5, 0.6, 0.7 m and 13 single-axis orientations."""
    # Keep the first observed in-plane orientation when aligning the camera
    # to the board normal. Its +z points into our OpenCV ChArUco board.
    yaw = np.arctan2(initial_camera_board[1, 0], initial_camera_board[0, 0])
    facing = Rotation.from_euler("z", yaw).as_matrix()
    variations = np.vstack((np.zeros(3), np.concatenate(
        [np.eye(3) * angle for angle in [30., 60., -30., -60.]])))
    rotations = Rotation.from_rotvec(np.deg2rad(variations)).as_matrix() @ facing
    w, h = BOARD_SIZE_M
    midpoints = np.array([[0., h/2, 0.], [w/2, 0., 0.], [w/2, h, 0.], [w, h/2, 0.]])
    visible = []
    for height in (.4, .5, .6, .7):
        limit = round(height / .05)
        coords = np.arange(-limit, limit + 1) * .05
        x, y = np.meshgrid(coords, coords, indexing="ij")
        positions = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -height)))
        R = np.tile(rotations, (len(positions), 1, 1))
        t = -(R @ np.repeat(positions, len(rotations), axis=0)[..., None])[..., 0]
        camera_points = R @ midpoints.T + t[..., None]
        depths = camera_points[:, 2]
        uvw = K @ camera_points
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = uvw[:, :2] / depths[:, None]
        keep = ((depths > 0).all(axis=1) & (uv > 0).all(axis=(1, 2)) &
                (uv < np.array(IMAGE_SIZE)[None, :, None]).all(axis=(1, 2)))
        visible.append(_pose(R[keep], t[keep]))
    return np.concatenate(visible)


def _ik(robot, targets, start_q, iterations=45):
    """Solve a batch of 6-D endpoints within the Tianji URDF joint limits."""
    q = np.broadcast_to(start_q, (len(targets), 7)).copy()
    active = np.arange(len(q))
    for _ in range(iterations):
        if not len(active):
            break
        links = np.asarray(robot._left_chain(q[active]))
        wrist = links[-1] @ robot._wrist
        target = targets[active]
        delta_t = target[:, :3, 3] - wrist[:, :3, 3]
        delta_r = Rotation.from_matrix(target[:, :3, :3] @ wrist[:, :3, :3].transpose(0, 2, 1)).as_rotvec()
        moving = (np.linalg.norm(delta_t, axis=1) > 2e-5) | (np.linalg.norm(delta_r, axis=1) > 5e-5)
        active = active[moving]
        if not len(active):
            break
        axes = links[..., :3, 2][:, moving].transpose(1, 0, 2)
        origins = links[..., :3, 3][:, moving].transpose(1, 0, 2)
        levers = wrist[moving, None, :3, 3] - origins
        J = np.concatenate((np.cross(axes, levers), axes), axis=2).transpose(0, 2, 1)
        JT = J.transpose(0, 2, 1)
        error = np.column_stack((delta_t[moving], delta_r[moving]))
        dual = np.linalg.solve(J @ JT + .0006 * np.eye(6), error[..., None])
        update = np.clip((JT @ dual)[..., 0], -.22, .22)
        q[active] = np.clip(q[active] + update, robot.limits[:, 0], robot.limits[:, 1])
    tcp = robot.flange(q)
    reachable = ((np.linalg.norm(targets[:, :3, 3] - tcp[:, :3, 3], axis=1) <= 2e-5) &
                 (np.linalg.norm(targets[:, :3, :3] - tcp[:, :3, :3], axis=(1, 2)) <= 8e-5))
    return q, tcp, reachable


class DVQFPlanner:
    """One acquisition episode, including a deterministic budgeted bootstrap."""
    def __init__(self, robot):
        self.robot = robot
        self.start = robot.flange(START_Q)
        self.cameras = None
        self.seeds = None
        self.used = set()
        self.bootstrap_index = 0

    def _bootstrap(self, attempt):
        if self.bootstrap_index == 0:
            self.bootstrap_index += 1
            return Candidate(DVQF_FIRST_ID + attempt, START_Q.copy(), self.start.copy()), {
                "selection_phase": "initialization", "bootstrap_angle_deg": 0.}
        # Fixed initial TCP, then four single-axis tilts. Every acquired image
        # consumes budget. Additional small offsets recover missed detections.
        angles = (10., 15., 7., 20., 5., 12., 18., 8., 13., 16., 9., 11.)
        for index in range(self.bootstrap_index - 1, len(angles) * 4):
            self.bootstrap_index = index + 2
            axis = "xy"[(index % 4) // 2]
            angle = angles[index // 4] * (-1 if index % 2 == 0 else 1)
            target = self.start.copy()
            target[:3, :3] = target[:3, :3] @ Rotation.from_euler(axis, angle, degrees=True).as_matrix()
            q, tcp, valid = _ik(self.robot, target[None], START_Q)
            if valid[0]:
                return Candidate(DVQF_FIRST_ID + attempt, q[0], tcp[0]), {
                    "selection_phase": "initialization", "bootstrap_axis": axis, "bootstrap_angle_deg": angle}
        raise ValueError("DVQF could not obtain an observable seed from the configured Tianji poses")

    def next_view(self, observations, X, previous_views):
        attempt = len(previous_views)
        if X is None or len(observations) < 5:
            return self._bootstrap(attempt)
        if self.cameras is None:
            camera_bank = _board_views(observations[0].T_camera_board)
            _, _, _, means = score_dvqf(camera_bank, observations, X)
            q, _, reachable = _ik(self.robot, means, START_Q)
            self.cameras, self.seeds = camera_bank[reachable], q[reachable]
            if not len(self.cameras):
                raise ValueError("No visible DVQF board-relative candidate has a reachable Tianji wrist target")
        scores, spreads, penalties, means = score_dvqf(self.cameras, observations, X)
        # Stable descending order, including the upstream reverse tie break.
        ordering = np.argsort(scores, kind="stable")[::-1]
        for index in ordering:
            key = int(index)
            if key in self.used:
                continue
            q, tcp, valid = _ik(self.robot, means[key:key+1], self.seeds[key])
            if valid[0]:
                self.used.add(key)
                decision = dict(selection_phase="dvqf", board_view_id=key,
                                candidate_count=len(self.cameras), dvqf_score=float(scores[key]),
                                prediction_spread=float(spreads[key]), near_penalty=int(penalties[key]),
                                history_pose_count=len(observations), T_camera_board=self.cameras[key].tolist(),
                                mean_T_base_gripper=means[key].tolist())
                return Candidate(DVQF_FIRST_ID + attempt, q[0], tcp[0]), decision
        raise ValueError("No remaining reachable DVQF candidate")
