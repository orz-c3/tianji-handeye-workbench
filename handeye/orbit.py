"""Lightweight orbit view of the Tianji links and selected camera pose."""
import math
import tkinter as tk
from functools import lru_cache
from tkinter import ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from .kinematics import BASE_LINK, RobotModel, T_BASE_BOARD, T_FLANGE_CAMERA, TCP_LINK
from .model_geometry import mesh_status, visual_parts
from .orbit_gl import MeshRenderer


VIEW_CENTER = np.array([.35, 0, 0.])


def _points(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def shaded_triangles(vertices, colors):
    faces = np.ascontiguousarray(np.concatenate(vertices), dtype=np.float32)
    normal = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-14)
    shade = .67 + .33 * np.abs(normal @ np.array([.3, -.4, .866]))
    return faces, (np.concatenate(colors) * shade[:, None]).astype("uint8")


@lru_cache(maxsize=2)
def _scene_parts(robot_version):
    parts = [(name, faces, np.rint(255 * np.asarray(rgb)).astype("uint8"))
             for name, faces, rgb in visual_parts(robot_version)]
    for row in range(6):
        for col in range(8):
            quad = np.array([[col, row, 0], [col+1, row, 0], [col+1, row+1, 0], [col, row+1, 0]]) * .025
            faces = _points(quad[[[0, 2, 1], [0, 3, 2]]], T_BASE_BOARD)
            color = np.full(3, 56 if (row+col) % 2 else 250, dtype="uint8")
            parts.append((BASE_LINK, faces, color))
    return tuple(parts)


class OrbitModel:
    def __init__(self, q=None, *, robot_version=None):
        self.robot = RobotModel(robot_version=robot_version)
        self.parts = _scene_parts(robot_version)
        self.floor = min(faces[:, :, 2].min() for name, faces, _ in self.parts if name == BASE_LINK)
        self.renderer = MeshRenderer.open()
        self.reset_view()
        self.set_pose(q if q is not None else self.robot.candidates(1)[0])

    def reset_view(self):
        self.yaw = math.radians(-56)
        self.pitch = math.radians(16)
        self.zoom = 1.

    def orbit(self, dx, dy):
        self.yaw -= .009 * dx
        self.pitch = np.clip(self.pitch + .009 * dy, -1.45, 1.45)

    def set_pose(self, q):
        self.q = np.array(q, copy=True)
        self.poses = self.robot.fk(q)
        self.software_mesh = None
        self.tcp = self.poses[TCP_LINK]
        self.camera = self.tcp @ T_FLANGE_CAMERA
        self.fixed_camera = self.poses["camera_link"]

    def _draw_software(self, draw, project):
        if self.software_mesh is None:
            vertices = [_points(faces, self.poses[name]) for name, faces, _ in self.parts]
            colors = [np.broadcast_to(color, (len(faces), 3)) for _, faces, color in self.parts]
            self.software_mesh = shaded_triangles(vertices, colors)
        vertices, colors = self.software_mesh
        screen = project(vertices)
        order = np.argsort(screen[:, :, 2].mean(axis=1))
        polygons = np.rint(screen[order, :, :2]).astype("int32").reshape(-1, 6).tolist()
        for xy, color in zip(polygons, colors[order].tolist()):
            draw.polygon(xy, fill=tuple(color))

    def render(self, width, height):
        scale = min(height / 2.16, width / 2.35) * self.zoom
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        basis = np.array([[-sy, cy, 0], [-sp*cy, -sp*sy, cp], [cp*cy, cp*sy, sp]])

        def project(points):
            view = (np.asarray(points) - VIEW_CENTER) @ basis.T
            return view * [scale, -scale, 1] + [width / 2, height / 2, 0]

        image = Image.new("RGB", (width, height), (233, 240, 243))
        draw = ImageDraw.Draw(image)
        for i in np.arange(-1.5, 1.75, .25):
            for ends in ([[i, -1.5, self.floor], [i, 1.5, self.floor]],
                         [[-1.5, i, self.floor], [1.5, i, self.floor]]):
                draw.line(project(ends)[:, :2].ravel().tolist(), fill=(204, 217, 223))
        if self.renderer is None:
            self._draw_software(draw, project)
        else:
            layer = self.renderer.render(self.parts, self.poses, width, height, basis, VIEW_CENTER, scale)
            image.paste(layer, mask=layer.getchannel("A"))
        mount = project([self.tcp[:3, 3], self.camera[:3, 3]])[:, :2]
        draw.line(mount.ravel().tolist(), fill=(100, 141, 151), width=1)
        # The red line on the fixed camera is also present in the source URDF.
        rays = np.array([[0, 0, 0], [-.045, -.033, .08], [.045, -.033, .08],
                         [.045, .033, .08], [-.045, .033, .08], [0, 0, .18]])
        for pose, color in [(self.fixed_camera, (174, 55, 37)), (self.camera, (0, 105, 148))]:
            optical = project(_points(rays, pose))[:, :2]
            for i, j in [(0,1), (0,2), (0,3), (0,4), (1,2), (2,3), (3,4), (4,1), (0,5)]:
                draw.line(optical[[i, j]].ravel().tolist(), fill=color, width=2)
        return image


class OrbitPanel(ttk.Frame):
    def __init__(self, parent, *, compact=False, robot_version=None):
        super().__init__(parent)
        self.robot_version = robot_version
        self.compact = compact
        self.model = None
        self.q = None
        self.view = None
        self.image = None
        self.canvas = tk.Canvas(self, width=180 if compact else 420, height=110 if compact else 270,
                                background="#e9f0f3", highlightthickness=0, cursor="hand2")
        self.canvas.pack(fill="both", expand=True)
        if not compact:
            footer = ttk.Frame(self)
            footer.pack(fill="x")
            ttk.Label(footer, text="左键环绕 · 滚轮缩放  |  蓝色为实验腕部相机，红色为固定相机").pack(side="left", padx=4)
            ttk.Button(footer, text="复位视角", command=self.reset).pack(side="right")
            self.model_label = ttk.Label(self, text=mesh_status(robot_version))
            self.model_label.pack(anchor="w", padx=4)
        self.pending = None
        self.anchor = (0, 0)
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.canvas.bind("<Double-Button-1>", lambda _e: self.reset())
        self.canvas.bind("<Configure>", lambda e: self.schedule())
        self.canvas.bind("<Map>", lambda e: self.schedule())

    def destroy(self):
        if self.pending is not None:
            self.after_cancel(self.pending)
        if self.model is not None and self.model.renderer is not None:
            self.model.renderer.close()
        super().destroy()

    def set_version(self, robot_version):
        if robot_version == self.robot_version:
            return
        if self.model is not None:
            self.view = self.model.yaw, self.model.pitch, self.model.zoom
            self.q = self.model.q
            if self.model.renderer is not None:
                self.model.renderer.close()
        self.robot_version = robot_version
        self.model = None
        if not self.compact:
            self.model_label.configure(text=mesh_status(robot_version))
        self.schedule()

    def reset(self):
        if self.model is not None:
            self.model.reset_view()
            self.schedule()

    def press(self, event):
        self.anchor = event.x, event.y

    def drag(self, event):
        if self.model is None:
            return
        self.model.orbit(event.x - self.anchor[0], event.y - self.anchor[1])
        self.anchor = event.x, event.y
        self.schedule()

    def wheel(self, event):
        if self.model is None:
            return
        self.model.zoom = np.clip(self.model.zoom * (1.12 ** (event.delta / 120)), .4, 4.)
        self.schedule()

    def set_q(self, q):
        self.q = None
        if q is not None:
            try:
                angles = np.asarray(q, dtype=float)
            except (TypeError, ValueError):
                angles = None
            if angles is not None and angles.shape == (7,) and np.isfinite(angles).all():
                self.q = angles.copy()
        self.schedule()

    def schedule(self):
        if self.pending is None:
            self.pending = self.after_idle(self.redraw)

    def redraw(self):
        self.pending = None
        if not self.canvas.winfo_ismapped():
            return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.canvas.delete("all")
        if self.q is None and self.compact:
            self.image = None
            self.canvas.create_text(width / 2, height / 2, text="此拍无关节姿态记录", fill="#4f6474")
            return
        if self.model is None:
            self.model = OrbitModel(self.q, robot_version=self.robot_version)
            if self.view is not None:
                self.model.yaw, self.model.pitch, self.model.zoom = self.view
        elif self.q is not None and not np.array_equal(self.q, self.model.q):
            self.model.set_pose(self.q)
        image = self.model.render(width, height)
        self.image = ImageTk.PhotoImage(image, master=self.canvas)
        self.canvas.create_image(0, 0, anchor="nw", image=self.image)
