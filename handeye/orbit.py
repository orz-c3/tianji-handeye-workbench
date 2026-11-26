"""Lightweight orbit view of the Tianji links and selected camera pose."""
import math
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from .kinematics import RobotModel, T_BASE_BOARD, T_FLANGE_CAMERA, TCP_LINK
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


def render_world(renderer, vertices, colors, width, height, yaw, pitch, center, scale, floor):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    basis = np.array([[-sy, cy, 0], [-sp*cy, -sp*sy, cp], [cp*cy, cp*sy, sp]])

    def project(points):
        view = (np.asarray(points) - center) @ basis.T
        return view * [scale, -scale, 1] + [width / 2, height / 2, 0]

    image = Image.new("RGB", (width, height), (233, 240, 243))
    draw = ImageDraw.Draw(image)
    for i in np.arange(-1.5, 1.75, .25):
        for ends in ([[i, -1.5, floor], [i, 1.5, floor]], [[-1.5, i, floor], [1.5, i, floor]]):
            xy = project(ends)[:, :2]
            draw.line(xy.reshape(-1).tolist(), fill=(204, 217, 223))
    if renderer is not None:
        layer = renderer.render(vertices, colors, width, height, basis, center, scale)
        image.paste(layer, mask=layer.getchannel("A"))
    else:
        screen = project(vertices)
        order = np.argsort(screen[:, :, 2].mean(axis=1))
        polygons = np.rint(screen[order, :, :2]).astype("int32").reshape(-1, 6).tolist()
        for xy, color in zip(polygons, colors[order].tolist()):
            draw.polygon(xy, fill=tuple(color))
    return image, project


class OrbitModel:
    def __init__(self):
        self.robot = RobotModel()
        self.parts = [(name, triangles, np.rint(255 * np.asarray(color)))
                      for name, triangles, color in visual_parts()]
        self.floor = min(faces[:, :, 2].min() for name, faces, _ in self.parts if name == "Link_Base")
        self.renderer = MeshRenderer.open()
        self.reset_view()
        self.set_pose(self.robot.candidates(1)[0])

    def reset_view(self):
        self.yaw = math.radians(-56)
        self.pitch = math.radians(16)
        self.zoom = 1.

    def orbit(self, dx, dy):
        self.yaw -= .009 * dx
        self.pitch = np.clip(self.pitch + .009 * dy, -1.45, 1.45)

    def set_pose(self, q):
        self.q = np.array(q, copy=True)
        poses = self.robot.fk(q)
        vertices, colors = [], []
        for name, faces, color in self.parts:
            vertices.append(_points(faces, poses[name]))
            colors.append(np.broadcast_to(color, (len(faces), 3)))
        # Checker pattern at the same size and pose as the calibration plate.
        for r in range(6):
            for c in range(8):
                quad = np.array([[c, r, 0], [c+1, r, 0], [c+1, r+1, 0], [c, r+1, 0]]) * .025
                vertices.append(_points(quad[[[0, 2, 1], [0, 3, 2]]], T_BASE_BOARD))
                colors.append(np.full((2, 3), 56 if (r+c) % 2 else 250))
        self.vertices, self.colors = shaded_triangles(vertices, colors)
        self.tcp = poses[TCP_LINK]
        self.camera = self.tcp @ T_FLANGE_CAMERA
        self.fixed_camera = poses["camera_link"]

    def render(self, width, height):
        scale = min(height / 2.16, width / 2.35) * self.zoom
        image, project = render_world(self.renderer, self.vertices, self.colors, width, height,
                                      self.yaw, self.pitch, VIEW_CENTER, scale, self.floor)
        draw = ImageDraw.Draw(image)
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
    def __init__(self, parent):
        super().__init__(parent)
        self.model = OrbitModel()
        self.canvas = tk.Canvas(self, width=420, height=270, highlightthickness=0, cursor="hand2")
        self.canvas.pack(fill="both", expand=True)
        footer = ttk.Frame(self)
        footer.pack(fill="x")
        ttk.Label(footer, text="左键环绕 · 滚轮缩放  |  蓝色为实验腕部相机，红色为固定相机").pack(side="left", padx=4)
        ttk.Label(self, text=mesh_status(), wraplength=560).pack(anchor="w", padx=4)
        ttk.Button(footer, text="复位视角", command=self.reset).pack(side="right")
        self.pending = None
        self.anchor = (0, 0)
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.canvas.bind("<Configure>", lambda e: self.schedule())
        self.canvas.bind("<Map>", lambda e: self.schedule())

    def destroy(self):
        if self.pending is not None:
            self.after_cancel(self.pending)
        if self.model.renderer is not None:
            self.model.renderer.close()
        super().destroy()

    def reset(self):
        self.model.reset_view()
        self.schedule()

    def press(self, event):
        self.anchor = event.x, event.y

    def drag(self, event):
        self.model.orbit(event.x - self.anchor[0], event.y - self.anchor[1])
        self.anchor = event.x, event.y
        self.schedule()

    def wheel(self, event):
        self.model.zoom = np.clip(self.model.zoom * (1.12 ** (event.delta / 120)), .4, 4.)
        self.schedule()

    def set_pose(self, q):
        self.model.set_pose(q)
        self.schedule()

    def schedule(self):
        if self.pending is None:
            self.pending = self.after_idle(self.redraw)

    def redraw(self):
        self.pending = None
        if not self.canvas.winfo_ismapped():
            return
        image = self.model.render(self.canvas.winfo_width(), self.canvas.winfo_height())
        self.image = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.image)
