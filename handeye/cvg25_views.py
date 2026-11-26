"""Preprogrammed, fixed-orientation Cartesian acquisitions for CVG25 on Tianji.

The upstream calibrate.py flattens np.meshgrid(x,y,z) with its default "xy"
indexing and sends every position at the configured tool orientation. The
coordinates here are in Tianji's Link_Base frame, in metres.
"""
import numpy as np

from .policies import Candidate


GRID_FIRST_ID = 1000
# TCP +Z points toward the board along base +X, with image up along base +Z
# for the nominal wrist mount. This commanded orientation is fixed in advance.
TCP_ORIENTATION = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
GRID_XYZ = np.stack(np.meshgrid(np.linspace(.52, .64, 4),
                                np.linspace(.12, .24, 4),
                                np.linspace(.38, .46, 3)), axis=-1).reshape(-1, 3)


def _solve_grid_pose(robot, target):
    # Fixed elbow configuration near the centre of this workstation.
    q = np.array([.79, -1.48, -1.01, -1.66, 1.54, .56, -.84])
    for _ in range(80):
        links = robot._left_chain(q)
        tcp = robot.flange(q)
        position, rotation = tcp[:3, 3], tcp[:3, :3]
        translation_error = target - position
        if (np.linalg.norm(translation_error) < 1e-7
                and np.linalg.norm(TCP_ORIENTATION - rotation) < 1e-7):
            return q, tcp

        # Tianji's seven revolute joint axes are local +Z. Express the
        # translational and angular Jacobians in the same base frame.
        axes = np.stack([link[:3, 2] for link in links])
        origins = np.stack([link[:3, 3] for link in links])
        jacobian = np.vstack((np.cross(axes, position - origins).T, axes.T))
        angular_error = .5 * np.cross(rotation.T, TCP_ORIENTATION.T).sum(axis=0)
        error = np.concatenate((translation_error, angular_error))
        dual = np.linalg.solve(jacobian @ jacobian.T + .0006 * np.eye(6), error)
        change = np.clip(jacobian.T @ dual, -.20, .20)
        q = np.clip(q + change, robot.limits[:, 0], robot.limits[:, 1])
    raise ValueError(f"Tianji IK could not reach CVG25 Cartesian grid position {target} m")


def grid_views(robot):
    """Return all 48 IK-validated candidates, ordered Y outer / X middle / Z inner."""
    views = []
    for index, target in enumerate(GRID_XYZ):
        q, tcp = _solve_grid_pose(robot, target)
        views.append(Candidate(GRID_FIRST_ID + index, q, tcp))
    return views


def grid_order(candidates, budget):
    """Predetermine the acquisition sequence using only grid IDs and TCP commands.

    With a smaller budget, sample evenly spaced indices of the canonical
    flattened sequence including the two end points. Failed captures consume
    their scheduled slots just as in the upstream fixed scan.
    """
    ordered = sorted(candidates, key=lambda view: view.id)
    if not 1 <= budget <= len(ordered):
        raise ValueError(f"CVG25 grid acquisition requires a budget in [1, {len(ordered)}]")
    ids = [view.id for view in ordered]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate CVG25 grid ID")
    for view in ordered:
        index = view.id - GRID_FIRST_ID
        pose = view.T_base_gripper
        if (not 0 <= index < len(GRID_XYZ)
                or not np.allclose(pose[:3, 3], GRID_XYZ[index], rtol=0, atol=2e-5)
                or not np.allclose(pose[:3, :3], TCP_ORIENTATION, rtol=0, atol=2e-5)):
            raise ValueError(f"View {view.id} does not match the predefined CVG25 grid")
    indices = np.rint(np.linspace(0, len(ids) - 1, budget)).astype(int)
    return [ids[i] for i in indices]
