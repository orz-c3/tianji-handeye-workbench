"""Mount the neutral DAX chassis, torso and head in the Tianji base frame."""
from copy import deepcopy
from math import atan2, hypot
import os
from xml.etree import ElementTree as ET

import numpy as np

from .kinematics import BASE_LINK, URDF_PATH, RobotModel, _transform


DAX_URDF = URDF_PATH.parents[1] / "DAX_Marvin" / "DAX_Marvin.urdf"


def _origin(element):
    origin = element.find("origin")
    return _transform(np.fromstring(origin.get("rpy"), sep=" "),
                      np.fromstring(origin.get("xyz"), sep=" "))


def _zero_poses(tree):
    children = {}
    for joint in tree.findall("joint"):
        parent = joint.find("parent").get("link")
        children.setdefault(parent, []).append((joint.find("child").get("link"), _origin(joint)))
    poses = {"base_link": np.eye(4)}
    pending = ["base_link"]
    while pending:
        parent = pending.pop()
        for child, local in children.get(parent, ()):
            poses[child] = poses[parent] @ local
            pending.append(child)
    return poses


def _shoulder_frame(poses):
    """Frame at the shoulder midpoint with +Y toward the left and +Z vertical."""
    left, right = (poses[name][:3, 3] for name in ("Base_L", "Base_R"))
    span = left - right
    return _transform((0., 0., atan2(-span[0], span[1])), (left + right) / 2)


def _numbers(values):
    return " ".join(format(float(v), ".16g") for v in values)


def body_elements():
    """Return (Tianji parent link, URDF visual) pairs with mesh URIs relative to Tianji/."""
    tree = ET.parse(DAX_URDF)
    poses = _zero_poses(tree)
    target = RobotModel().fk(np.zeros(7))
    # Both chassis frames are Z-up. Keeping gravity vertical keeps all three
    # wheels level, while centering the rigid torso distributes the shoulder
    # spacing difference equally between the two unmodified Tianji mounts.
    mounting = _shoulder_frame(target) @ np.linalg.inv(_shoulder_frame(poses))
    visuals = []
    for link in tree.findall("link"):
        name = link.get("name")
        for original in link.findall("visual"):
            source = original.find("geometry/mesh").get("filename")
            if not source.startswith("meshes/dax/"):
                continue
            visual = deepcopy(original)
            visual.set("name", "dax_" + name)
            pose = mounting @ poses[name] @ _origin(original)
            rotation = pose[:3, :3]
            rpy = (atan2(rotation[2, 1], rotation[2, 2]),
                   atan2(-rotation[2, 0], hypot(rotation[0, 0], rotation[1, 0])),
                   atan2(rotation[1, 0], rotation[0, 0]))
            visual.find("origin").attrib.update(xyz=_numbers(pose[:3, 3]), rpy=_numbers(rpy))
            path = os.path.relpath(DAX_URDF.parent / source, URDF_PATH.parent)
            visual.find("geometry/mesh").set("filename", path.replace(os.sep, "/"))
            material = visual.find("material")
            material.set("name", "dax_" + material.get("name"))
            visuals.append((BASE_LINK, visual))
    return tuple(visuals)
