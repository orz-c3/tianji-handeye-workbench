"""Isaac Sim eye-in-hand scene and RTX image acquisition.

Run with Isaac Sim's python.bat as a module from the project root.
Transforms use column vectors, metres and optical camera coordinates.
"""

import argparse
import json
from pathlib import Path
import time
import traceback
from xml.etree import ElementTree as ET

import numpy as np

from .robot_versions import add_robot_argument, get_robot_version

ROOT = Path(__file__).resolve().parents[1]
SCENE = get_robot_version().scene_path
ROBOT = "/World/Tianji"
BOARD = "/World/Board"
OPTICAL_TO_USD = np.diag([1., -1., -1., 1.])
INSPECTION_EYE = (2.5, 2.0, 1.28)
INSPECTION_TARGET = (.24, 0., .0)


def save_validation_depths(directory, depth_name, sensor, count):
    """Persist raw ordered frames; the first file is also the legacy depth field."""
    frames = sensor.last_validation_depths
    metadata = sensor.last_validation_depth_metadata
    if len(frames) != count or len(metadata) != count or count < 1:
        raise ValueError("Incomplete validation depth burst")
    first = Path(depth_name)
    names = [first.name] + [f"{first.stem}_{i:03d}{first.suffix}" for i in range(2, count + 1)]
    for name, frame in zip(names, frames, strict=True):
        np.save(directory / name, frame, allow_pickle=False)
    return dict(depth_frames=names, depth_frame_metadata=list(metadata))


def gf_matrix(transform):
    from pxr import Gf

    return Gf.Matrix4d(*np.asarray(transform, dtype=float).T.ravel().tolist())


def link_prims(stage):
    from pxr import Usd, UsdGeom
    from .kinematics import BASE_LINK

    base = stage.GetPrimAtPath(f"{ROBOT}/{BASE_LINK}")
    return {p.GetName(): p for p in Usd.PrimRange(base) if p.IsA(UsdGeom.Xform)}


def apply_pose(stage, links, robot, q):
    from pxr import UsdGeom

    world = robot.fk(q)
    for name, prim in links.items():
        parent = prim.GetParent().GetName()
        local = np.linalg.solve(world[parent], world[name]) if parent in world else world[name]
        op = UsdGeom.Xformable(prim).GetOrderedXformOps()[0]
        op.Set(gf_matrix(local))


def define_robot(stage, model):
    from pxr import UsdGeom, Vt
    from .kinematics import BASE_LINK
    from .model_geometry import visual_parts

    root = UsdGeom.Xform.Define(stage, ROBOT)
    parents = {}
    for joint in ET.parse(model.urdf_path).getroot().findall("joint"):
        child = joint.find("child").get("link")
        parents[child] = joint.find("parent").get("link")
    def link_path(link):
        if link == BASE_LINK:
            return root.GetPath().AppendChild(link)
        return link_path(parents[link]).AppendChild(link)

    links = {}
    for link in [BASE_LINK, *parents]:
        xform = UsdGeom.Xform.Define(stage, link_path(link))
        xform.AddTransformOp()
        links[link] = xform.GetPrim()
    visuals = [(node.get("name"), visual) for node in ET.parse(model.appearance_path).findall("link")
               for visual in node.findall("visual")]
    parts = visual_parts(model.version)
    for index, ((link, triangles, rgb), (owner, visual)) in enumerate(zip(parts, visuals, strict=True)):
        if owner != link:
            raise ValueError(f"Appearance mesh {index} belongs to {owner}, received {link}")
        mesh = UsdGeom.Mesh.Define(stage, links[link].GetPath().AppendChild(f"Visual_{index}"))
        source = visual.find("geometry/mesh")
        if source is not None:
            mesh.GetPrim().SetDocumentation(source.get("filename"))
        if visual.get("name"):
            mesh.GetPrim().SetDisplayName(visual.get("name"))
        # STL repeats three vertices per face. Index equal positions without
        # rounding or simplifying the triangulation.
        points, indices = np.unique(
            np.asarray(triangles, dtype=np.float32).reshape(-1, 3), axis=0, return_inverse=True
        )
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles), 3, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices.reshape(-1).astype(np.int32)))
        mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.array([points.min(0), points.max(0)])))
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDisplayColorAttr([tuple(float(c) for c in rgb)])
    return links


def board_mesh(stage, texture, width, height):
    """Coalesce the strictly binary print into coplanar, per-face colored quads."""
    from pxr import UsdGeom, Vt

    rows, cols = texture.shape
    binary = texture > 127
    # Include a white 5 mm print margin beyond the 8 x 6 pattern.
    rectangles = [(-.005, -.005, width + .005, 0., True),
                  (-.005, height, width + .005, height + .005, True),
                  (-.005, 0., 0., height, True), (width, 0., width + .005, height, True)]
    y_edges = [0, *(np.flatnonzero(np.any(binary[1:] != binary[:-1], axis=1)) + 1), rows]
    for y0, y1 in zip(y_edges, y_edges[1:]):
        row = binary[y0]
        x_edges = [0, *(np.flatnonzero(row[1:] != row[:-1]) + 1), cols]
        for x0, x1 in zip(x_edges, x_edges[1:]):
            rectangles.append((x0*width/cols, y0*height/rows,
                               x1*width/cols, y1*height/rows, row[x0]))
    # Two solid color meshes avoid texture filtering and material-ID interpolation.
    for white in (True, False):
        points = []
        for x0, y0, x1, y1, is_white in rectangles:
            if is_white == white:
                points.extend([(x0, y0, 0), (x0, y1, 0), (x1, y1, 0), (x1, y0, 0)])
        mesh = UsdGeom.Mesh.Define(stage, BOARD + ("/Paper" if white else "/Ink"))
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([4] * (len(points)//4))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(points), dtype=np.int32)))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateDisplayColorAttr([(0.85, 0.85, 0.85) if white else (.008, .008, .008)])


def build_scene(q, robot_version=None):
    from pxr import Usd, UsdGeom, UsdLux, Gf
    from .kinematics import TCP_LINK, RobotModel, T_BASE_BOARD, T_FLANGE_CAMERA
    from .vision import board_texture

    model = get_robot_version(robot_version)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    links = define_robot(stage, model)
    apply_pose(stage, links, RobotModel(robot_version=model), q)
    camera = UsdGeom.Camera.Define(stage, links[TCP_LINK].GetPath().AppendChild("WristCamera"))
    camera.AddTransformOp().Set(gf_matrix(T_FLANGE_CAMERA @ OPTICAL_TO_USD))
    camera.CreateFocalLengthAttr(5.75)
    camera.CreateHorizontalApertureAttr(6.4)
    camera.CreateVerticalApertureAttr(4.8)
    camera.CreateClippingRangeAttr((.005, 100.))
    board = UsdGeom.Xform.Define(stage, BOARD)
    board.AddTransformOp().Set(gf_matrix(T_BASE_BOARD))
    board_mesh(stage, board_texture(), .20, .15)
    sky = UsdLux.DomeLight.Define(stage, "/World/Sky")
    sky.CreateIntensityAttr(900.)
    stage.GetRootLayer().customLayerData = {**model.metadata(),
        "appearance": model.appearance_path.name, "appearance_urdf_sha256": model.appearance_sha256,
        "cameraSettings": {
        "Perspective": {"position": Gf.Vec3d(*INSPECTION_EYE), "target": Gf.Vec3d(*INSPECTION_TARGET)},
        "boundCamera": "/OmniverseKit_Persp"}}
    if not stage.GetRootLayer().Export(str(model.scene_path)):
        raise OSError(f"Failed to export {model.scene_path}")


class IsaacCamera:
    """Place the left arm at a commanded pose and return a fresh RTX RGB observation."""

    capture_backend = "isaac-live"
    depth_type = "distance_to_image_plane"
    depth_unit = "m"
    rgb_depth_registered = True
    depth_synchronized = True

    def __init__(self, headless=True, depth=False, *, robot_version=None):
        self.model = get_robot_version(robot_version)
        self.headless = headless
        self.depth_enabled = depth
        self.last_depth = None
        self.last_validation_depths = ()
        self.last_validation_depth_metadata = ()
        self._render_sequence = 0
        self.depth_annotator = None
        self.app = None

    def __enter__(self):
        from isaacsim import SimulationApp
        self.app = SimulationApp({"headless": self.headless, "width": 640, "height": 480,
                                  "disable_viewport_updates": self.headless,
                                  "renderer": "RaytracedLighting", "multi_gpu": False,
                                  "extra_args": ["--/rtx/post/dlss/execMode=2"]})
        try:
            self._open()
        except BaseException:
            traceback.print_exc()
            self.app.close(exit_code=1)
            raise
        return self

    def _open(self):
        import omni.usd
        from .kinematics import TCP_LINK, RobotModel
        import omni.replicator.core as rep
        from pxr import UsdGeom

        ctx = omni.usd.get_context()
        ctx.open_stage(self.model.scene_path.as_posix())
        self.stage = ctx.get_stage()
        metadata = self.stage.GetRootLayer().customLayerData
        if not self.model.matches(metadata):
            raise ValueError("Rebuild the Isaac scene for the current Tianji URDF")
        if metadata.get("appearance_urdf_sha256") != self.model.appearance_sha256:
            raise ValueError("Rebuild the Isaac scene for the current full-body appearance")
        self.links = link_prims(self.stage)
        self.robot = RobotModel(robot_version=self.model)
        self.flange = self.links[TCP_LINK]
        self.camera = self.flange.GetChild("WristCamera")
        if not self.camera:
            raise ValueError(f"WristCamera is missing from {self.model.scene_path.name}")
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        self.rep = rep
        self.product = rep.create.render_product(str(self.camera.GetPath()), (640, 480))
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annotator.attach(self.product)
        if self.depth_enabled:
            self.depth_annotator = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
            self.depth_annotator.attach(self.product)
        rep.orchestrator.set_capture_on_play(False)
        self._usd_geom = UsdGeom

    def acquire(self, q, *, with_depth=None):
        self.last_depth = None
        self.last_validation_depths = ()
        self.last_validation_depth_metadata = ()
        apply_pose(self.stage, self.links, self.robot, q)
        self.app.update()
        return self._render_at_pose(q, with_depth=with_depth)

    def _render_at_pose(self, q, *, with_depth=None):
        with_depth = self.depth_enabled if with_depth is None else with_depth
        if with_depth and not self.depth_enabled:
            raise ValueError("Camera depth acquisition is disabled")
        deadline = time.monotonic() + 190
        while True:
            self.app.update()
            self.rep.orchestrator.step(rt_subframes=6, delta_time=0.0)
            frame = self.annotator.get_data()
            data = np.asarray(frame["data"] if isinstance(frame, dict) else frame)
            if with_depth:
                depth_frame = self.depth_annotator.get_data()
                depth = np.asarray(depth_frame["data"] if isinstance(depth_frame, dict) else depth_frame)
            if (data.size and (not with_depth or depth.size)) or time.monotonic() >= deadline:
                break
        if data.shape not in ((480, 640, 3), (480, 640, 4)):
            raise RuntimeError(f"Invalid RGB annotator frame shape {data.shape}")
        if with_depth:
            if depth.shape not in ((480, 640), (480, 640, 1)):
                raise RuntimeError(f"Invalid metric depth annotator frame shape {depth.shape}")
            self.last_depth = depth.reshape(480, 640).astype(np.float32, copy=True)
        actual_flange = self._world(self.flange)
        if not np.allclose(actual_flange, self.robot.flange(q), atol=2e-5):
            raise ValueError("USD flange and URDF FK disagree")
        self._render_sequence += 1
        return data[:, :, :3].copy(), actual_flange

    def acquire_validation_depth(self, q, count):
        """Position once and trigger a separate synchronous RTX acquisition for each depth frame."""
        if not self.depth_enabled or count < 1:
            raise ValueError("Validation depth acquisition requires enabled metric depth and a positive count")
        first_image, first_pose = self.acquire(q)
        frames, metadata = [], []
        measured = first_pose
        for index in range(count):
            if index:
                _, measured = self._render_at_pose(q)
                if not np.allclose(measured, first_pose, rtol=0, atol=2e-5):
                    raise ValueError("Wrist moved during a validation depth burst")
            frames.append(self.last_depth)
            metadata.append(dict(render_sequence=self._render_sequence, monotonic_ns=time.monotonic_ns(),
                                 T_measured=measured.tolist(), synchronized=True, stationary=True))
        self.last_depth = frames[0]
        self.last_validation_depths = tuple(frames)
        self.last_validation_depth_metadata = tuple(metadata)
        return first_image, first_pose

    def _world(self, prim):
        return np.asarray(self._usd_geom.XformCache().GetLocalToWorldTransform(prim)).T.copy()

    def truth(self):
        flange_camera = np.linalg.solve(self._world(self.flange), self._world(self.camera)) @ OPTICAL_TO_USD
        return flange_camera, self._world(self.stage.GetPrimAtPath(BOARD))

    def __exit__(self, *exc):
        if exc[0]:
            traceback.print_exception(*exc)
        self.annotator.detach(self.product)
        if self.depth_annotator is not None:
            self.depth_annotator.detach(self.product)
        self.product.destroy()
        self.app.close(exit_code=int(exc[0] is not None))


def capture_views(output, poses, headless, *, view_ids=None, layout="candidates", robot_version=None):
    from PIL import Image
    from .kinematics import BASE_LINK, TCP_LINK, T_BASE_BOARD
    from .vision import BOARD_SIZE_M

    view_ids = range(len(poses)) if view_ids is None else view_ids
    if len(view_ids) != len(poses) or len(set(view_ids)) != len(poses):
        raise ValueError("Every capture pose needs a unique view ID")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output/"manifest.json").exists():
        raise FileExistsError(f"Dataset already exists in {output}")
    model = get_robot_version(robot_version)
    with IsaacCamera(headless=headless, depth=True, robot_version=model) as sensor:
        views = []
        for index, (view_id, q) in enumerate(zip(view_ids, poses), start=1):
            rgb, g = sensor.acquire(q)
            path = output / f"view_{view_id:03d}.png"
            Image.fromarray(rgb).save(path)
            depth_path = output / f"depth_{view_id:03d}.npy"
            np.save(depth_path, sensor.last_depth, allow_pickle=False)
            views.append({"id": view_id, "image": path.name, "depth": depth_path.name,
                          "q": list(q), "T_base_gripper": g.tolist()})
            print(f"RTX frame {index}/{len(poses)}, view {view_id}", flush=True)
        x, b = sensor.truth()
        (output/"truth.json").write_text(json.dumps({"T_gripper_camera": x.tolist(),
                                                   "T_base_board": b.tolist()}, indent=2))
        (output/"manifest.json").write_text(json.dumps({"source": "isaac-rtx", **model.metadata(),
            "acquisition": layout,
            "base_frame": BASE_LINK, "gripper_frame": TCP_LINK,
            "appearance": model.appearance_path.name, "appearance_urdf_sha256": model.appearance_sha256,
            "depth_type": "distance_to_image_plane", "depth_unit": "m",
            "reference_point_base": (T_BASE_BOARD @ [BOARD_SIZE_M[0]/2, BOARD_SIZE_M[1]/2, 0, 1])[:3].tolist(),
            "camera": str(sensor.camera.GetPath()), "views": views}, indent=2))


def view_scene(snapshot=None, robot_version=None):
    """Start an inspection-only viewport. Gesture overrides live in this Kit process."""
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": False, "width": 1040, "height": 720,
                         "extra_args": [
                             "--/exts/omni.kit.viewport.window/bindings/camera/TumbleGesture=Any LeftButton",
                             "--/exts/omni.kit.viewport.window/startup/selectionManipulator/enabled=false",
                         ]})
    import omni.usd
    from omni.kit.viewport.utility import get_active_viewport
    from isaacsim.core.utils.viewports import set_camera_view

    ctx = omni.usd.get_context()
    ctx.open_stage(get_robot_version(robot_version).scene_path.as_posix())
    for _ in range(5):
        app.update()
    get_active_viewport().camera_path = "/OmniverseKit_Persp"
    set_camera_view(eye=list(INSPECTION_EYE), target=list(INSPECTION_TARGET))
    for prim in ctx.get_stage().Traverse():
        ctx.set_pickable(str(prim.GetPath()), False)
    if snapshot is not None:
        import carb
        import omni.replicator.core as rep
        from PIL import Image
        viewport = get_active_viewport()
        assert str(viewport.camera_path) == "/OmniverseKit_Persp"
        assert carb.settings.get_settings().get("/exts/omni.kit.viewport.window/bindings/camera/TumbleGesture") == "Any LeftButton"
        # Read the same perspective through a dedicated RTX render product.
        product = rep.create.render_product(str(viewport.camera_path), (1040, 720))
        annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        annotator.attach(product)
        deadline = time.monotonic() + 90
        while app.is_running():
            app.update()
            rep.orchestrator.step(rt_subframes=6, delta_time=0.)
            frame = annotator.get_data()
            pixels = np.asarray(frame["data"] if isinstance(frame, dict) else frame)
            if pixels.shape[:2] == (720, 1040):
                Image.fromarray(pixels[:, :, :3]).save(snapshot)
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("Timed out waiting for the inspection render")
        annotator.detach(product)
        product.destroy()
        print(f"Saved inspection viewport to {snapshot}", flush=True)
        app.close()
        return
    while app.is_running():
        app.update()
    app.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_robot_argument(parser)
    parser.add_argument("action", choices=("build", "capture", "view"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--layout", choices=("candidates", "cvg25_grid"), default="candidates",
                        help="Capture ordinary candidates or a CVG25 grid with independent evaluation views")
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--snapshot", type=Path, help="In view mode, save the inspection viewport and exit")
    args = parser.parse_args()
    if args.layout == "cvg25_grid" and args.action != "capture":
        parser.error("--layout cvg25_grid applies to capture")
    if args.action == "view":
        view_scene(args.snapshot, args.robot_version)
        return
    from .kinematics import RobotModel

    model = get_robot_version(args.robot_version)
    robot = RobotModel(robot_version=model)
    poses = robot.candidates(args.count, args.seed)
    if args.action == "build":
        build_scene(poses[0], model)
    else:
        view_ids = list(range(len(poses)))
        dataset_name = "tianji_full_body_rgbd"
        if args.layout == "cvg25_grid":
            from .cvg25_views import grid_views
            grid = grid_views(robot)
            view_ids.extend(view.id for view in grid)
            poses = np.concatenate((poses, [view.q for view in grid]))
            dataset_name = "tianji_cvg25_grid_rgbd"
        output = args.output or model.dataset_path(ROOT / "datasets" / dataset_name)
        capture_views(output, poses, headless=True, view_ids=view_ids, layout=args.layout, robot_version=model)


if __name__ == "__main__":
    main()

