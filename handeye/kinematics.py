"""Tianji M6 dual-arm kinematics for a stationary eye-in-hand calibration experiment.

Transforms T_A_B map column vectors from frame B into A. Poses and dimensions
use metres. Joint angles use radians. Base is Link_Base. The gripper pose is the left TCP from the source URDF.
"""
from dataclasses import dataclass
from xml.etree import ElementTree as ET

import numpy as np
from .robot_versions import get_robot_version


BASE_LINK = "Link_Base"
TCP_LINK = "TCP_Link_L"
MODEL_ID = get_robot_version().model_id
LEFT_JOINTS = tuple(f"Joint{i}_L" for i in range(1, 8))
# The right elbow is parked inside its URDF limits for all observations.
RIGHT_PARK = (0., -.8, 0., -1.2, 0., 0., 0.)
URDF_PATH = get_robot_version().urdf_path
URDF_SHA256 = get_robot_version().urdf_sha256


def _transform(rpy=(0., 0., 0.), xyz=(0., 0., 0.)):
    roll, pitch, yaw = rpy
    cr, cp, cy = np.cos([roll, pitch, yaw])
    sr, sp, sy = np.sin([roll, pitch, yaw])
    m = np.eye(4)
    m[:3, :3] = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    m[:3, 3] = xyz
    return m


# Simulator-private mounting geometry. Only observations and robot encoders
# should be supplied to the estimator and policy. OpenCV camera axes are
# x right, y down, z forward. The virtual wrist camera is fixed relative to the left TCP.
T_FLANGE_CAMERA = _transform(np.radians([3., -4., 5.]), [0.015, -0.105, 0.085])
T_BASE_BOARD = np.array([
    [0., 0., 1., 1.12],
    [-1., 0., 0., .25],
    [0., -1., 0., .60],
    [0., 0., 0., 1.],
])


@dataclass
class _Joint:
    name: str
    parent: str
    child: str
    origin: np.ndarray
    axis_skew: np.ndarray
    limits: tuple

    def transform(self, theta):
        """URDF origin followed by rotation about the local joint axis."""
        theta = np.asarray(theta)[..., None, None]
        rotation = np.eye(3) + np.sin(theta) * self.axis_skew
        rotation += (1 - np.cos(theta)) * (self.axis_skew @ self.axis_skew)
        result = np.broadcast_to(self.origin, (*theta.shape[:-2], 4, 4)).copy()
        result[..., :3, :3] = self.origin[:3, :3] @ rotation
        return result


class RobotModel:
    def __init__(self, urdf_path=None, *, robot_version=None):
        if urdf_path is not None and robot_version is not None:
            raise ValueError("Specify either urdf_path or robot_version")
        tree = ET.parse(get_robot_version(robot_version).urdf_path if urdf_path is None else urdf_path)
        children = {}
        for node in tree.findall("joint"):
            origin = node.find("origin")
            pose = _transform(
                np.fromstring(origin.get("rpy"), sep=" "),
                np.fromstring(origin.get("xyz"), sep=" "),
            )
            axis = node.find("axis")
            x, y, z = np.fromstring(axis.get("xyz"), sep=" ") if axis is not None else np.zeros(3)
            skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
            limit = node.find("limit")
            bounds = (-np.inf, np.inf) if limit is None else (
                float(limit.get("lower", "-inf")), float(limit.get("upper", "inf"))
            )
            joint = _Joint(node.get("name"), node.find("parent").get("link"),
                           node.find("child").get("link"), pose, skew, bounds)
            children.setdefault(joint.parent, []).append(joint)

        self._tree = []
        pending = list(children[BASE_LINK])
        while pending:
            joint = pending.pop()
            self._tree.append(joint)
            pending.extend(children.get(joint.child, ()))
        by_name = {joint.name: joint for joint in self._tree}
        self._arm = [by_name[name] for name in LEFT_JOINTS]
        self.limits = np.array([joint.limits for joint in self._arm])
        self._park = {f"Joint{i}_R": v for i, v in enumerate(RIGHT_PARK, start=1)}
        self._mount = self.fk(np.zeros(7))["Base_L"]
        self._wrist = by_name["JointTCP_L"].origin

    def fk(self, q):
        """Return all URDF link frames for a single left-arm configuration."""
        angles = dict(zip(LEFT_JOINTS, np.asarray(q, dtype=float), strict=True))
        angles.update(self._park)
        poses = {BASE_LINK: np.eye(4)}
        for joint in self._tree:
            local = joint.transform(angles[joint.name]) if joint.name in angles else joint.origin
            poses[joint.child] = poses[joint.parent] @ local
        return poses

    def _left_chain(self, q):
        angles = np.asarray(q, dtype=float)
        if angles.shape[-1:] != (7,):
            raise ValueError("Expected seven left arm joint angles.")
        links = []
        pose = self._mount
        for i, joint in enumerate(self._arm):
            pose = pose @ joint.transform(angles[..., i])
            links.append(pose)
        return links

    def flange(self, q):
        """Return T_Link_Base_TCP_Link_L for one pose (7,) or batches (...,7)."""
        return self._left_chain(q)[-1] @ self._wrist

    def candidates(self, count=64, seed=2023):
        """Sample valid joint poses in the forward workspace of the left arm.

        Uses an approximate mount and target location to pre-screen endpoints.
        The same deterministic pool can be reused by every selection strategy.
        Motion between endpoints in this kinematic benchmark is instantaneous.
        """
        if count < 1:
            raise ValueError("Candidate count must be positive.")
        rng = np.random.default_rng(seed)
        # Nominal calibration-fixture priors are deliberately inexact. The
        # visibility test neither ranks candidates nor uses the hidden extrinsic.
        fixture = _transform(xyz=[.015, -.10, .08])
        corner_offsets = np.array([[0., 0., 0.], [.2, 0., 0.],
                                   [0., .15, 0.], [.2, .15, 0.]])
        corners = corner_offsets @ T_BASE_BOARD[:3, :3].T + T_BASE_BOARD[:3, 3] + [.005, -.007, .005]
        low = np.maximum(self.limits[:, 0], [-.95, -1.45, -.95, -1.85, -.85, -.9, -.85])
        high = np.minimum(self.limits[:, 1], [.95, -.40, .95, -.55, .85, .9, .85])
        poses = []
        remaining = count
        for _ in range(200):
            batch = rng.uniform(low, high, size=(max(1024, 8 * min(count, 2048)), 7))
            chain = self._left_chain(batch)
            camera = chain[-1] @ self._wrist @ fixture
            delta = corners - camera[:, None, :3, 3]
            points = delta @ camera[:, :3, :3]
            depth = points[..., 2]
            # Reserve a border for mount uncertainty and pixel noise.
            u = 575 * points[..., 0] / np.maximum(depth, 1e-6) + 319.5
            v = 575 * points[..., 1] / np.maximum(depth, 1e-6) + 239.5
            visible = np.all((depth > .26) & (depth < .9) & (u > 80) & (u < 560)
                             & (v > 75) & (v < 405), axis=1)
            # Elbow stays on its own side and wrist stays ahead of the torso.
            visible &= (chain[3][:, 1, 3] > .28) & (chain[-1][:, 0, 3] > .37)
            accepted = batch[visible][:remaining]
            poses.append(accepted)
            remaining -= len(accepted)
            if remaining == 0:
                return np.concatenate(poses)
        raise RuntimeError(f"Only {count - remaining} visible poses found.")
