"""Offscreen OpenGL rendering for the Tk orbit preview."""
from contextlib import contextmanager
from itertools import groupby
from operator import itemgetter
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image


class MeshRenderer:
    @classmethod
    def open(cls):
        # The Windows Isaac installation ships both libraries. Standalone
        # installs can use their own packages or the Pillow renderer.
        try:
            import glfw
            from OpenGL import GL
        except (ImportError, OSError):
            sim = Path(os.environ.get("ISAAC_SIM_PATH", "D:/Isaac/Sim"))
            packages = sim / "kit" / "python" / "Lib" / "site-packages"
            if not packages.is_dir():
                return None
            if str(packages) not in sys.path:
                sys.path.append(str(packages))
            try:
                import glfw
                from OpenGL import GL
            except (ImportError, OSError):
                return None
        if not glfw.init():
            return None
        glfw.default_window_hints()
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        glfw.window_hint(glfw.SAMPLES, 4)
        try:
            window = glfw.create_window(1, 1, "", None, None)
        finally:
            glfw.default_window_hints()
        if not window:
            return None
        try:
            return cls(glfw, GL, window)
        except Exception:
            glfw.destroy_window(window)
            raise

    def __init__(self, glfw, gl, window):
        self.glfw, self.gl, self.window = glfw, gl, window
        self.link_lists = []
        self.size = (1, 1)
        with self.current():
            gl.glEnable(gl.GL_DEPTH_TEST)
            gl.glClearColor(0., 0., 0., 0.)
            gl.glEnable(gl.GL_LIGHTING)
            gl.glEnable(gl.GL_COLOR_MATERIAL)
            gl.glLightModelfv(gl.GL_LIGHT_MODEL_AMBIENT, (.67, .67, .67, 1.))
            # Two opposed directional lights reproduce the preview's flat, two-sided shading.
            for light, sign in ((gl.GL_LIGHT0, 1), (gl.GL_LIGHT1, -1)):
                gl.glEnable(light)
                gl.glLightfv(light, gl.GL_DIFFUSE, (.33, .33, .33, 1.))
                gl.glLightfv(light, gl.GL_POSITION, (.3*sign, -.4*sign, .866*sign, 0.))

    @contextmanager
    def current(self):
        previous = self.glfw.get_current_context()
        self.glfw.make_context_current(self.window)
        try:
            yield
        finally:
            self.glfw.make_context_current(previous)

    def close(self):
        if self.window is not None:
            from OpenGL import contextdata
            with self.current():
                # Release the client array references retained by PyOpenGL for this context.
                contextdata.cleanupContext()
            # Destruction releases this context's display lists. GLFW also serves the other panels.
            self.glfw.destroy_window(self.window)
            self.window = None

    def _compile_links(self, parts):
        gl = self.gl
        gl.glEnableClientState(gl.GL_VERTEX_ARRAY)
        gl.glEnableClientState(gl.GL_NORMAL_ARRAY)
        for link, group in groupby(parts, key=itemgetter(0)):
            display_list = gl.glGenLists(1)
            gl.glNewList(display_list, gl.GL_COMPILE)
            for _, faces, color in group:
                faces = np.ascontiguousarray(faces, dtype=np.float32)
                normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
                normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-14)
                gl.glColor3ub(*color)
                gl.glVertexPointer(3, gl.GL_FLOAT, 0, faces.reshape(-1, 3))
                gl.glNormalPointer(gl.GL_FLOAT, 0, np.repeat(normals, 3, axis=0))
                gl.glDrawArrays(gl.GL_TRIANGLES, 0, len(faces) * 3)
            gl.glEndList()
            self.link_lists.append((link, display_list))
        gl.glDisableClientState(gl.GL_VERTEX_ARRAY)
        gl.glDisableClientState(gl.GL_NORMAL_ARRAY)

    def render(self, parts, poses, width, height, basis, center, scale):
        gl = self.gl
        matrix = np.eye(4, dtype=np.float32)
        matrix[:3, :3] = basis * np.array([[2 * scale / width], [2 * scale / height], [-.1]])
        matrix[:3, 3] = -matrix[:3, :3] @ center
        with self.current():
            if self.size != (width, height):
                self.glfw.set_window_size(self.window, width, height)
                self.size = width, height
            if not self.link_lists:
                self._compile_links(parts)
            gl.glViewport(0, 0, width, height)
            gl.glMatrixMode(gl.GL_PROJECTION)
            gl.glLoadMatrixf(matrix.T.copy())
            gl.glMatrixMode(gl.GL_MODELVIEW)
            gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
            for link, display_list in self.link_lists:
                gl.glLoadMatrixf(poses[link].T.astype(np.float32))
                gl.glCallList(display_list)
            data = gl.glReadPixels(0, 0, width, height, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE)
        # Multisample resolve already premultiplies the RGB channels by coverage.
        return Image.frombytes("RGBa", self.size, data, "raw", "RGBa", 0, -1).convert("RGBA")
