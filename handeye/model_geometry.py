"""Assemble and load the complete DAX exterior on the original Tianji joint tree."""
from functools import lru_cache
from hashlib import sha256
import json
from xml.etree import ElementTree as ET

import numpy as np
from .kinematics import _transform
from .robot_versions import get_robot_version


# The original 809 assembly can still be regenerated from its verified shells.
ORIGINAL = get_robot_version("809")
MESH_DIR = ORIGINAL.urdf_path.parent / "meshes"
SOURCES = json.loads((MESH_DIR / "sources.json").read_text(encoding="utf-8"))
VERIFIED = {item["link"]: item for item in SOURCES["meshes"]}
APPEARANCE_PATH = get_robot_version().appearance_path


def mesh_status(robot_version=None):
    return f"DAX X7-EDU 机身 · 天机 M6 CCS {get_robot_version(robot_version).version} 双臂"


def _mesh_triangles(model, link, geometry):
    path = (model.appearance_path.parent / geometry.get("filename")).resolve()
    data = path.read_bytes()
    if model.version == "809" and link in VERIFIED:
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
    tree = ET.parse(ORIGINAL.urdf_path.with_name("tianji_verified_meshes.urdf"))
    links = {link.get("name"): link for link in tree.findall("link")}
    for name in ("Link_Base", "Link_Stand"):
        for visual in links[name].findall("visual"):
            links[name].remove(visual)
    # The CAD mounting poses for the fixed chassis, wheels and grippers
    # are expressed directly in the named Tianji link frames.
    for mount in ET.parse(ORIGINAL.urdf_path.parent / "appearance" / "mounts.xml").findall("link"):
        links[mount.get("name")].extend(mount.findall("visual"))
    for owner, visual in arm_elements():
        links[owner].append(visual)
    ET.indent(tree, space="  ")
    tree.write(ORIGINAL.appearance_path, encoding="utf-8", xml_declaration=True)


def _vector(text):
    return np.fromstring(text, sep=" ")


def _box(size):
    corners = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]) * size / 2
    quads = np.array([[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5],
                      [2, 3, 7, 6], [3, 0, 4, 7]])
    return corners[quads[:, [[0, 1, 2], [0, 2, 3]]]].reshape(-1, 3, 3)


def _sphere(radius):
    # A closed UV sphere for URDF markers such as the 696 left TCP.
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 9)[1:-1, None]
    longitude = np.arange(16) * (2 * np.pi / 16)
    x = np.cos(latitude) * np.cos(longitude)
    y = np.cos(latitude) * np.sin(longitude)
    rings = radius * np.stack((x, y, np.broadcast_to(np.sin(latitude), x.shape)), axis=-1)
    next_ring_point = np.roll(rings, -1, axis=1)
    lower, upper = rings[:-1], rings[1:]
    sides = (np.stack((lower, next_ring_point[:-1], upper), axis=-2),
             np.stack((upper, next_ring_point[:-1], next_ring_point[1:]), axis=-2))
    south = np.broadcast_to([0, 0, -radius], rings[0].shape)
    north = np.broadcast_to([0, 0, radius], rings[-1].shape)
    caps = (np.stack((south, next_ring_point[0], rings[0]), axis=-2),
            np.stack((north, rings[-1], next_ring_point[-1]), axis=-2))
    return np.concatenate([faces.reshape(-1, 3, 3) for faces in (*sides, *caps)])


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


@lru_cache(maxsize=2)
def visual_parts(robot_version=None):
    """Return (link name, local triangles in metres, RGB) for each present visual."""
    model = get_robot_version(robot_version)
    robot = ET.parse(model.appearance_path)
    parts = []
    for link in robot.findall("link"):
        name = link.get("name")
        for visual in link.findall("visual"):
            geometry = visual.find("geometry")[0]
            color = tuple(_vector(visual.find("material/color").get("rgba"))[:3])
            origin = visual.find("origin")
            pose = _transform(_vector(origin.get("rpy")), _vector(origin.get("xyz")))
            if geometry.tag == "mesh":
                faces = _mesh_triangles(model, name, geometry)
            elif geometry.tag == "box":
                faces = _box(_vector(geometry.get("size")))
            elif geometry.tag == "sphere":
                faces = _sphere(float(geometry.get("radius")))
            elif geometry.tag == "cylinder":
                half = float(geometry.get("length")) / 2
                faces = _cylinder([0, 0, -half], [0, 0, half], float(geometry.get("radius")))
            else:
                raise ValueError(f"Unsupported URDF primitive {geometry.tag}")
            parts.append((name, faces @ pose[:3, :3].T + pose[:3, 3], color))
    return tuple(parts)


if __name__ == "__main__":
    build_appearance()
