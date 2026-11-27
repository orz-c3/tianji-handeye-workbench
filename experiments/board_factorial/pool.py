"""Reachable multi-orientation catalogues with predeclared full and cropped view strata."""
import numpy as np

from handeye.policies import Candidate
from handeye.vision import BOARD_SIZE_M, IMAGE_SIZE, K, SQUARE_M


# Nominal fixture survey and nominal wrist-camera mount, as in RobotModel.candidates.
# The online policy never reads the simulated transforms used to evaluate accuracy.
_NOMINAL_MOUNT = np.eye(4)
_NOMINAL_MOUNT[:3, 3] = [.015, -.10, .08]
_NOMINAL_BOARD = np.array([[0., 0., 1., 1.125], [-1., 0., 0., .243],
                           [0., -1., 0., .605], [0., 0., 0., 1.]])
_LOW = np.array([-.95, -1.45, -.95, -1.85, -.85, -.9, -.85])
_HIGH = np.array([.95, -.40, .95, -.55, .85, .9, .85])
BOOTSTRAP_MARGIN_PX = 82.
_W, _H = BOARD_SIZE_M
_OUTLINE = np.array([[0., 0., 0.], [_W, 0., 0.], [_W, _H, 0.], [0., _H, 0.]])
_POINTS = np.array([[i*SQUARE_M, j*SQUARE_M, 0.] for j in range(1, 6) for i in range(1, 8)])
_SURVEY_POINTS = np.vstack((_OUTLINE, _POINTS)) @ _NOMINAL_BOARD[:3, :3].T + _NOMINAL_BOARD[:3, 3]
_LAST = np.array(IMAGE_SIZE) - 1


def _work_envelope(chain):
    # Same conservative endpoint workspace and parked right arm as the arm candidate bank.
    return (chain[3][..., 1, 3] > .28) & (chain[-1][..., 0, 3] > .37)


def allowed_joints(robot, q):
    q = np.asarray(q)
    if (q.shape != (7,) or not np.isfinite(q).all()
            or np.any(q < np.maximum(_LOW, robot.limits[:, 0]))
            or np.any(q > np.minimum(_HIGH, robot.limits[:, 1]))):
        return False
    return bool(_work_envelope(robot._left_chain(q)))


def _visibility(tcp_poses):
    camera = tcp_poses @ _NOMINAL_MOUNT
    xyz = (_SURVEY_POINTS - camera[..., None, :3, 3]) @ camera[..., :3, :3]
    z = xyz[..., 2]
    uv = xyz[..., :2] / np.maximum(z[..., None], 1e-8) * np.diag(K)[:2] + K[:2, 2]
    border = np.minimum(uv, _LAST - uv).min(axis=-1)
    margin = border[..., :4].min(axis=-1)
    front = (camera[..., :3, 3] - _NOMINAL_BOARD[:3, 3]) @ _NOMINAL_BOARD[:3, 2] < 0.
    possible = (front & (z[..., :4].min(axis=-1) > .26) & (z[..., :4].max(axis=-1) < .9)
                & ((border[..., 4:] >= 4.).sum(axis=-1) >= 6))
    return margin, possible


def nominal_margin(view):
    """Minimum signed image border distance of the four nominal printed outside corners."""
    margin, _ = _visibility(view.T_base_gripper)
    return float(margin)


def plausible_view(view):
    """Same nominal working depth, front face and minimum visible corners in both arms."""
    _, possible = _visibility(view.T_base_gripper)
    return bool(possible)


def build_pool(robot, seed):
    """Draw 48 poses per nominal margin band, keep the first common pose well inside."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 43891]))
    low = np.maximum(_LOW, robot.limits[:, 0])
    high = np.minimum(_HIGH, robot.limits[:, 1])
    # A reserve for the pre-fit nominal projection, near-edge whole views,
    # mildly cropped views, and more strongly cropped views, respectively.
    bands = [(BOOTSTRAP_MARGIN_PX, np.inf), (8., BOOTSTRAP_MARGIN_PX),
             (-45., 0.), (-110., -45.)]
    groups = [[] for _ in bands]
    for _ in range(256):
        q = rng.uniform(low, high, size=(2048, 7))
        chain = robot._left_chain(q)
        allowed = _work_envelope(chain)
        q = q[allowed]
        tcp = chain[-1][allowed] @ robot._wrist
        margin, possible = _visibility(tcp)
        for group, (minimum, maximum) in zip(groups, bands):
            needed = 48 - len(group)
            ids = np.flatnonzero(possible & (minimum <= margin) & (margin < maximum))[:needed]
            group.extend((q[i].copy(), tcp[i].copy()) for i in ids)
        if all(len(group) == 48 for group in groups):
            first = groups[0].pop(0)
            rest = [pair for group in groups for pair in group]
            ordered = [first, *(rest[i] for i in rng.permutation(len(rest)))]
            return [Candidate(2000+i, joints, pose) for i, (joints, pose) in enumerate(ordered)]
    raise RuntimeError(f"Could not fill the nominal visibility strata for seed {seed}: {[len(g) for g in groups]}")
