"""Build visual-only adaptations of Marvin arm shells for the Tianji 809 arm.

Run `python -m handeye.arm_appearance` to regenerate the two extended STLs.
All poses are expressed in the original Tianji link frames.
"""
from copy import deepcopy
import struct
from xml.etree import ElementTree as ET

import numpy as np

from .kinematics import _transform
from .robot_versions import get_robot_version


URDF_PATH = get_robot_version("809").urdf_path
MODEL_DIR = URDF_PATH.parent
# Distance along parent +Y to joint 3 in the source 696 arm, in metres.
SOURCE_JOINT3_Y = .287
FACET = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attribute", "<u2")])


def _origin(node):
    origin = node.find("origin")
    return _transform(np.fromstring(origin.get("rpy"), sep=" "),
                      np.fromstring(origin.get("xyz"), sep=" "))


def _vector(values):
    return " ".join(format(x, ".15g") for x in values)


def _set_origin(visual, T):
    r = T[:3, :3]
    pitch = np.arctan2(-r[2, 0], np.hypot(r[0, 0], r[1, 0]))
    if np.hypot(r[0, 0], r[1, 0]) < 1e-10:
        roll, yaw = 0., np.arctan2(-r[0, 1], r[1, 1])
    else:
        roll, yaw = np.arctan2(r[2, 1], r[2, 2]), np.arctan2(r[1, 0], r[0, 0])
    visual.find("origin").attrib.update(xyz=_vector(T[:3, 3]), rpy=_vector([roll, pitch, yaw]))


def build_upper_arms():
    """Extend only the shaft of link 3 along local -Z. Both end fittings stay rigid."""
    tianji = ET.parse(URDF_PATH)
    dest = MODEL_DIR / "appearance"
    dest.mkdir(exist_ok=True)
    for side in ("L", "R"):
        source = MODEL_DIR / f"meshes/marvin/Arm_{side}3_Link.STL"
        data = source.read_bytes()
        facets = np.frombuffer(data, dtype=FACET, offset=84).copy()
        (count,) = struct.unpack_from("<I", data, 80)
        if count != len(facets):
            raise ValueError(f"Invalid STL facet count in {source}")
        target_joint = tianji.find(f"joint[@name='Joint3_{side}']")
        # The parent +Y at J3 corresponds to local +Z at zero. The extension
        # goes towards link 2, from the link 3 origin back along local -Z.
        delta = _origin(target_joint)[1, 3] - SOURCE_JOINT3_Y
        if not np.isclose(delta, .113):
            raise ValueError(f"Unexpected 809/696 J3 spacing difference for {side}")
        z = facets["v"][:, :, 2].astype(float)
        # Both boundaries lie inside the nearly cylindrical shaft. Everything
        # between the end ring and the first cut retains its surface details.
        weight = np.clip((-.095 - z) / .035, 0., 1.)
        facets["v"][:, :, 2] = z - weight * delta
        v = facets["v"].astype(float)
        normals = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        facets["normal"] = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
        path = dest / f"Link3_{side}_adapted.STL"
        path.write_bytes(b"Marvin 696 shaft adapted to Tianji 809 joint spacing".ljust(80)
                         + struct.pack("<I", count) + facets.tobytes())


def arm_elements():
    """Yield (Tianji link name, URDF visual) with paths relative to Tianji/."""
    tianji = ET.parse(URDF_PATH)
    for side in ("L", "R"):
        link = f"Link3_{side}"
        shell = deepcopy(tianji.find(f"link[@name='{link}']/visual"))
        shell.set("name", f"{link}_adapted_696_shell")
        shell.find("geometry/mesh").set("filename", f"appearance/{link}_adapted.STL")
        yield link, shell

    # Rz(pi) maps the donor's right link-6 centre of mass and rotated inertia
    # into the 809 link frame (COM residual < 0.05 micrometre).
    wrist = deepcopy(tianji.find("link[@name='Link6_R']/visual"))
    wrist.set("name", "Link6_R_Marvin_shell")
    wrist.find("geometry/mesh").set("filename", "meshes/marvin/Arm_R6_Link.STL")
    _set_origin(wrist, _transform([0., 0., np.pi]))
    yield "Link6_R", wrist


if __name__ == "__main__":
    build_upper_arms()
