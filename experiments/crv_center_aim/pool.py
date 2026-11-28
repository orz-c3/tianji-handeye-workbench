"""Match the desktop CRV optical centers to board-facing, upright camera poses."""
import numpy as np
from scipy.optimize import least_squares

from experiments.board_factorial.pool import _HIGH, _LOW, _NOMINAL_BOARD, _NOMINAL_MOUNT
from handeye.policies import Candidate
from handeye.vision import BOARD_SIZE_M, K


TARGET = (_NOMINAL_BOARD @ np.r_[np.asarray(BOARD_SIZE_M) / 2, 0., 1.])[:3]
UP = np.array([0., 0., 1.])
WIDTH, HEIGHT = BOARD_SIZE_M
OUTLINE = np.array([[0, 0, 0], [WIDTH, 0, 0], [WIDTH, HEIGHT, 0], [0, HEIGHT, 0]])
BASE_CORNERS = OUTLINE @ _NOMINAL_BOARD[:3, :3].T + _NOMINAL_BOARD[:3, 3]


def upright_camera(position):
    forward = TARGET - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, UP)
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
    pose[:3, 3] = position
    return pose


def _solve(robot, q0, target, lower, upper):
    # Match the optical center and all three camera axes. Soft inequality
    # residuals enforce the same elbow/wrist workspace as RobotModel.candidates.
    def evaluate(q):
        links = np.asarray(robot._left_chain(q))
        camera = links[-1] @ robot._wrist @ _NOMINAL_MOUNT
        position = camera[:3, 3]
        origins, axes = links[:, :3, 3], links[:, :3, 2]
        jac_pos = np.cross(axes, position - origins).T
        jac_rot = np.cross(axes[:, None, :], camera[:3, :3].T[None, :, :])
        elbow_y = links[3, 1, 3]
        wrist_x = links[-1, 0, 3]
        residual = np.r_[position - target[:3, 3], (camera[:3, :3] - target[:3, :3]).T.ravel(),
                         min(0., elbow_y - .28001), min(0., wrist_x - .37001)]
        elbow_jac = np.zeros(7)
        if elbow_y < .28001:
            elbow_jac[:4] = np.cross(axes[:4], links[3, :3, 3] - origins[:4])[:, 1]
        wrist_jac = np.zeros(7)
        if wrist_x < .37001:
            wrist_jac = np.cross(axes, links[-1, :3, 3] - origins)[:, 0]
        jac = np.vstack((jac_pos, jac_rot.reshape(7, 9).T, elbow_jac, wrist_jac))
        return residual, jac

    solved = least_squares(lambda q: evaluate(q)[0], q0, jac=lambda q: evaluate(q)[1],
                           bounds=(lower, upper), max_nfev=100,
                           gtol=1e-13, ftol=1e-13, xtol=1e-13)
    return solved.x, np.max(np.abs(solved.fun))


def _aim(robot, sample, lower, upper):
    camera = robot.flange(sample) @ _NOMINAL_MOUNT
    target = upright_camera(camera[:3, 3])
    xyz = (BASE_CORNERS - target[:3, 3]) @ target[:3, :3]
    uvw = xyz @ K.T
    uv = uvw[:, :2] / xyz[:, 2:]
    # Same nominal full-board clearance and depth bounds as the desktop pool.
    if not (((xyz[:, 2] > .26) & (xyz[:, 2] < .9)).all() and
            ((uv > [80., 75.]) & (uv < [560., 405.])).all()):
        return None
    for start in (sample, (lower + upper) / 2.):
        q, error = _solve(robot, start, target, lower, upper)
        if error < 1e-7:
            return q
    return None


def paired_pools(robot, seed):
    """Return the desktop pool, an upright look-at pool, and endpoint diagnostics."""
    joints = robot.candidates(48, np.random.SeedSequence([seed, 8317]))
    baseline = [Candidate(2000+i, q, robot.flange(q)) for i, q in enumerate(joints)]
    lower, upper = np.maximum(robot.limits[:, 0], _LOW), np.minimum(robot.limits[:, 1], _HIGH)
    # For an unreachable look-at command, use the nearest unused optical center
    # with a feasible look-at pose in an independent, deterministic reserve bank.
    reserve = robot.candidates(384, np.random.SeedSequence([seed, 8317, 1]))
    reserve_centers = (robot.flange(reserve) @ _NOMINAL_MOUNT)[:, :3, 3]
    unavailable = set()
    aimed, position_control, pairs = [], [], []
    for view in baseline:
        camera = view.T_base_gripper @ _NOMINAL_MOUNT
        control = view
        q = _aim(robot, view.q, lower, upper)
        replacement = q is None
        if replacement:
            distances = np.linalg.norm(reserve_centers - camera[:3, 3], axis=1)
            for i in np.argsort(distances, kind="stable"):
                if i in unavailable:
                    continue
                q = _aim(robot, reserve[i], lower, upper)
                unavailable.add(i)
                if q is not None:
                    control = Candidate(view.id, reserve[i], robot.flange(reserve[i]))
                    break
            if q is None:
                raise ValueError(f"No reachable replacement for seed {seed}, view {view.id}")
        tcp = robot.flange(q)
        achieved = tcp @ _NOMINAL_MOUNT
        control_camera = control.T_base_gripper @ _NOMINAL_MOUNT
        desired = upright_camera(control_camera[:3, 3])
        pairs.append(dict(view_id=view.id, replaced=replacement,
                          original_to_aimed_m=float(np.linalg.norm(achieved[:3, 3] - camera[:3, 3])),
                          control_to_aimed_m=float(np.linalg.norm(achieved[:3, 3] - control_camera[:3, 3])),
                          aimed_max_rotation_entry_error=float(np.max(abs(achieved[:3, :3] - desired[:3, :3])))))
        position_control.append(dict(id=view.id, q=control.q.tolist(),
                                     T_base_gripper=control.T_base_gripper.tolist()))
        aimed.append(Candidate(view.id, q, tcp))
    diagnostics = dict(seed=seed, nominal_target_base_m=TARGET.tolist(),
                       nominal_mount=_NOMINAL_MOUNT.tolist(), camera_up_base=UP.tolist(),
                       replacement_count=sum(pair["replaced"] for pair in pairs),
                       pairs=pairs, position_control=position_control)
    return baseline, aimed, diagnostics
