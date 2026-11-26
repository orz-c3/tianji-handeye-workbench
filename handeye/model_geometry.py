"""Assemble and load the complete DAX exterior on the original Tianji joint tree."""
from functools import lru_cache
from hashlib import sha256
import json
from xml.etree import ElementTree as ET

import numpy as np
from .kinematics import URDF_PATH, _transform


MESH_DIR = URDF_PATH.parent / "meshes"
SOURCES = json.loads((MESH_DIR / "sources.json").read_text(encoding="utf-8"))
VERIFIED = {item["link"]: item for item in SOURCES["meshes"]}
APPEARANCE_PATH = URDF_PATH.with_name("tianji_full_appearance.urdf")


def mesh_status():
    return "DAX 整机外观 · 天机 V4 双臂 · 第 3 节外壳及腕端按安装位适配"


def _mesh_triangles(link, geometry):
    path = (APPEARANCE_PATH.parent / geometry.get("filename")).resolve()
    data = path.read_bytes()
    if link in VERIFIED:
        item = VERIFIED[link]
        if path != MESH_DIR / item["file"] or sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"STL differs from verified source for {link}: {path}")
    record = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    if len(data) != 84 + record.itemsize * int.from_bytes(data[80:84], "little"):
        raise ValueError(f"Invalid binary STL: {path}")
    return np.frombuffer(data, dtype=record, offset=84)["vertices"] * _vector(geometry.get("scale", "1 1 1"))


def build_appearance():
    """Write a portable-relative visual URDF; retain Tianji joints and verified collision data."""
    from .arm_appearance import arm_elements, build_upper_arms

    build_upper_arms()
    tree = ET.parse(URDF_PATH.with_name("tianji_verified_meshes.urdf"))
    links = {link.get("name"): link for link in tree.findall("link")}
    for name in ("Link_Base", "Link_Stand"):
        for visual in links[name].findall("visual"):
            links[name].remove(visual)
    # The CAD mounting poses for the fixed chassis, wheels and grippers
    # are expressed directly in the named Tianji link frames.
    for mount in ET.parse(URDF_PATH.parent / "appearance" / "mounts.xml").findall("link"):
        links[mount.get("name")].extend(mount.findall("visual"))
    for owner, visual in arm_elements():
        links[owner].append(visual)
    ET.indent(tree, space="  ")
    tree.write(APPEARANCE_PATH, encoding="utf-8", xml_declaration=True)


def _vector(text):
    return np.fromstring(text, sep=" ")


def _box(size):
    corners = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]) * size / 2
    quads = np.array([[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5],
                      [2, 3, 7, 6], [3, 0, 4, 7]])
    return corners[quads[:, [[0, 1, 2], [0, 2, 3]]]].reshape(-1, 3, 3)


def _cylinder(start, end, radius):
    # Orient a capped cylinder between two points expressed in the same link.
    start, end = np.asarray(start), np.asarray(end)
    axis = (end - start) / np.linalg.norm(end - start)
    u = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    angle = np.arange(20) * (2 * np.pi / 20)
    ring = radius * (np.outer(np.cos(angle), u) + np.outer(np.sin(angle), v))
    a, b = start + ring, end + ring
    a1, b1 = np.roll(a, -1, axis=0), np.roll(b, -1, axis=0)
    return np.concatenate([np.stack(tri, axis=1) for tri in (
        (a, a1, b1), (a, b1, b), (np.broadcast_to(start, a.shape), a1, a),
        (np.broadcast_to(end, b.shape), b, b1))])


@lru_cache(maxsize=1)
def visual_parts():
    """Return (link name, local triangles in metres, RGB) for each present visual."""
    robot = ET.parse(APPEARANCE_PATH)
    parts = []
    for link in robot.findall("link"):
        name = link.get("name")
        for visual in link.findall("visual"):
            geometry = visual.find("geometry")[0]
            color = tuple(_vector(visual.find("material/color").get("rgba"))[:3])
            origin = visual.find("origin")
            pose = _transform(_vector(origin.get("rpy")), _vector(origin.get("xyz")))
            if geometry.tag == "mesh":
                faces = _mesh_triangles(name, geometry)
            elif geometry.tag == "box":
                faces = _box(_vector(geometry.get("size")))
            elif geometry.tag == "cylinder":
                half = float(geometry.get("length")) / 2
                faces = _cylinder([0, 0, -half], [0, 0, half], float(geometry.get("radius")))
            else:
                raise ValueError(f"Unsupported URDF primitive {geometry.tag}")
            parts.append((name, faces @ pose[:3, :3].T + pose[:3, 3], color))
    return tuple(parts)


if __name__ == "__main__":
    build_appearance()
