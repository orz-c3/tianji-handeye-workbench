"""Offscreen OpenGL rendering for the Tk orbit preview."""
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
        except ImportError:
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
        window = glfw.create_window(1, 1, "", None, None)
        if not window:
            return None
        return cls(glfw, GL, window)

    def __init__(self, glfw, gl, window):
        self.glfw, self.gl, self.window = glfw, gl, window
        glfw.make_context_current(window)
        self.display_list = gl.glGenLists(1)
        self.uploaded_vertices = None
        self.size = (1, 1)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glClearColor(0., 0., 0., 0.)

    def close(self):
        self.glfw.destroy_window(self.window)

    def render(self, vertices, colors, width, height, basis, center, scale):
        gl = self.gl
        self.glfw.make_context_current(self.window)
        if self.size != (width, height):
            self.glfw.set_window_size(self.window, width, height)
            self.size = width, height
        if self.uploaded_vertices is not vertices:
            # Compile the original triangles once per robot configuration.
            # Mouse motion only updates the camera matrix.
            gl.glEnableClientState(gl.GL_VERTEX_ARRAY)
            gl.glEnableClientState(gl.GL_COLOR_ARRAY)
            gl.glVertexPointer(3, gl.GL_FLOAT, 0, vertices.reshape(-1, 3))
            gl.glColorPointer(3, gl.GL_UNSIGNED_BYTE, 0, np.repeat(colors, 3, axis=0))
            gl.glNewList(self.display_list, gl.GL_COMPILE)
            gl.glDrawArrays(gl.GL_TRIANGLES, 0, len(vertices) * 3)
            gl.glEndList()
            self.uploaded_vertices = vertices

        matrix = np.eye(4, dtype=np.float32)
        matrix[:3, :3] = basis * np.array([[2 * scale / width], [2 * scale / height], [-.1]])
        matrix[:3, 3] = -matrix[:3, :3] @ center
        gl.glViewport(0, 0, width, height)
        gl.glLoadMatrixf(matrix.T.copy())
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        gl.glCallList(self.display_list)
        data = gl.glReadPixels(0, 0, width, height, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE)
        # Multisample resolve already premultiplies the RGB channels by coverage.
        return Image.frombytes("RGBa", self.size, data, "raw", "RGBa", 0, -1).convert("RGBA")
