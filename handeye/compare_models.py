"""Side-by-side full-mesh views of the DAX–Marvin backup and current Tianji."""
import argparse
import math
import os
import tkinter as tk
from functools import lru_cache
from pathlib import Path
from tkinter import ttk
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from .kinematics import RIGHT_PARK, RobotModel, _transform
from .model_geometry import visual_parts
from .orbit import _points, render_world, shaded_triangles
from .orbit_gl import MeshRenderer


PROJECT = Path(__file__).resolve().parents[1]
DAX_URDF = PROJECT / "DAX_Marvin" / "DAX_Marvin.urdf"
PREVIEW = PROJECT / "Tianji" / "对比预览.png"
HEADINGS = ("备份模型 · DAX + Marvin M6", "当前模型 · DAX + 天机 M6 V4")
DESCRIPTIONS = ("原拼装双臂 · 第 3 关节偏移 287 mm", "天机双臂 · 第 3 关节偏移 400 mm")
INK = (34, 55, 68)


def _origin(node):
    origin = node.find("origin")
    if origin is None:
        return np.eye(4)
    return _transform(np.fromstring(origin.get("rpy", "0 0 0"), sep=" "),
                      np.fromstring(origin.get("xyz", "0 0 0"), sep=" "))


def _backup_parts():
    tree = ET.parse(DAX_URDF)
    children = {}
    angles = {f"Arm_{side}{i}_Joint": q for side in ("L", "R")
              for i, q in enumerate(RIGHT_PARK, 1)}
    for joint in tree.findall("joint"):
        parent = joint.find("parent").get("link")
        transform = _origin(joint)
        q = angles.get(joint.get("name"), 0.)
        if q:
            # All nonzero DAX joints in this comparison rotate about local Z.
            if not np.array_equal(np.fromstring(joint.find("axis").get("xyz"), sep=" "), [0, 0, 1]):
                raise ValueError(f"Unexpected rotation axis for {joint.get('name')}")
            transform = transform @ _transform(rpy=(0., 0., q))
        children.setdefault(parent, []).append((joint.find("child").get("link"), transform))
    poses = {"base_link": np.eye(4)}
    pending = ["base_link"]
    while pending:
        parent = pending.pop()
        for child, transform in children.get(parent, ()):
            poses[child] = poses[parent] @ transform
            pending.append(child)

    record = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    stls = {}
    for link in tree.findall("link"):
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            path = DAX_URDF.parent / mesh.get("filename")
            if path not in stls:
                stls[path] = np.frombuffer(path.read_bytes(), dtype=record, offset=84)["vertices"]
            scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            faces = _points(stls[path] * scale, poses[link.get("name")] @ _origin(visual))
            color = np.fromstring(visual.find("material/color").get("rgba"), sep=" ")[:3]
            yield faces, color


class _Scene:
    def __init__(self, parts):
        vertices, colors = [], []
        for faces, color in parts:
            vertices.append(faces)
            colors.append(np.broadcast_to(np.rint(255 * np.asarray(color)), (len(faces), 3)))
        self.faces, self.colors = shaded_triangles(vertices, colors)
        # Only a vertical translation is applied. Both lowest points touch z=0.
        floor = self.faces[:, :, 2].min()
        self.faces[:, :, 2] -= floor
        self.renderer = MeshRenderer.open()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()


@lru_cache(maxsize=4)
def _font(size, bold=False):
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for path in (fonts / ("msyhbd.ttc" if bold else "msyh.ttc"),
                 Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")):
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


class Comparison:
    def __init__(self):
        self.backup = _Scene(_backup_parts())
        poses = RobotModel().fk(RIGHT_PARK)
        self.current = _Scene((_points(faces, poses[name]), color) for name, faces, color in visual_parts())
        self.reset()

    def reset(self):
        self.yaw = math.radians(-25)
        self.pitch = math.radians(12)
        self.zoom = 1.

    def render(self, width, height):
        pane = width // 2
        header, footer = 78, 54
        view_height = max(1, height - header - footer)
        center = np.array([.12, 0., .85])
        scale = min(view_height / 2.03, pane / 1.68) * self.zoom
        sheet = Image.new("RGB", (width, height), (247, 250, 251))
        draw = ImageDraw.Draw(sheet)
        for i, scene in enumerate((self.backup, self.current)):
            layer, _ = render_world(scene.renderer, scene.faces, scene.colors, pane, view_height,
                                    self.yaw, self.pitch, center, scale, 0.)
            x = pane * i
            sheet.paste(layer, (x, header))
            draw.text((x + 19, 10), HEADINGS[i], font=_font(22, True), fill=INK)
            draw.text((x + 20, 46), DESCRIPTIONS[i], font=_font(15), fill=(69, 91, 103))
        draw.line((pane, 0, pane, height-footer), fill=(162, 182, 190))
        length = round(.25 * scale)
        right = 20 + length
        y = height - 26
        draw.line((20, y, right, y), fill=INK, width=2)
        for x in (20, right):
            draw.line((x, y-4, x, y+4), fill=INK, width=2)
        draw.text((right+8, y), "250 mm", font=_font(14), fill=INK, anchor="lm")
        draw.text((pane+15, y), "原网格适配部位 · 左右上臂、右腕、双夹爪",
                  font=_font(14), fill=(115, 76, 15), anchor="lm")
        return sheet

    def close(self):
        self.backup.close()
        self.current.close()


class ComparisonWindow:
    def __init__(self, root):
        self.root = root
        root.title("整机模型对比 · DAX + Marvin / DAX + 天机 M6 V4")
        root.geometry("1160x735")
        root.minsize(850, 500)
        bar = ttk.Frame(root, padding=(12, 6))
        bar.pack(side="bottom", fill="x")
        ttk.Label(bar, text="左键拖动同步环绕 · 滚轮同步缩放 · 两侧使用相同关节角和比例尺").pack(side="left")
        ttk.Button(bar, text="复位视角", command=self.reset).pack(side="right")
        self.canvas = tk.Canvas(root, highlightthickness=0, cursor="hand2")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_text(15, 20, anchor="nw", text="正在加载两套 URDF 的原始网格…")
        root.update_idletasks()
        self.comparison = Comparison()
        self.pending = None
        self.anchor = (0, 0)
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.canvas.bind("<Configure>", lambda event: self.schedule())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.schedule()

    def reset(self):
        self.comparison.reset()
        self.schedule()

    def press(self, event):
        self.anchor = event.x, event.y

    def drag(self, event):
        x, y = self.anchor
        self.comparison.yaw -= .009 * (event.x-x)
        self.comparison.pitch = np.clip(self.comparison.pitch + .009 * (event.y-y), -1.45, 1.45)
        self.anchor = event.x, event.y
        self.schedule()

    def wheel(self, event):
        self.comparison.zoom = np.clip(self.comparison.zoom * 1.12 ** (event.delta/120), .35, 4.)
        self.schedule()

    def schedule(self):
        if self.pending is None:
            self.pending = self.root.after_idle(self.redraw)

    def redraw(self):
        self.pending = None
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if width < 2 or not self.canvas.winfo_ismapped():
            return
        sheet = self.comparison.render(width, height)
        self.image = ImageTk.PhotoImage(sheet)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.image)

    def close(self):
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        self.comparison.close()
        self.root.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Save the standard side-by-side PNG")
    if parser.parse_args().preview:
        comparison = Comparison()
        try:
            comparison.render(1440, 848).save(PREVIEW)
        finally:
            comparison.close()
    else:
        window = tk.Tk()
        ComparisonWindow(window)
        window.mainloop()
