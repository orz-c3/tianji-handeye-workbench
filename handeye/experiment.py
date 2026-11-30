"""Run a budgeted, closed-loop eye-in-hand calibration experiment.

An action is one reachable joint configuration. Each acquisition delivers its
own wrist frame (RGB or RGB-D). Hold-out frames are processed after acquisition.
"""
import argparse
import csv
import importlib
import json
import os
from shutil import copyfile
from dataclasses import replace
from datetime import datetime
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from .vision import (BOARD_CENTER_ID, BOARD_SIZE_M, IMAGE_SIZE, K, cv2, detect_board,
                     board_from_corners, detect_corners, estimate_handeye, pose_error,
                     render_board, render_board_depth)
from .cvg25 import fit_rgbd
from .policies import Candidate, Observation, State, diverse_view, information_view, project, random_view
from .robot_versions import add_robot_argument, get_robot_version
from experiments.board_factorial.policy import ONLINE_METHOD

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "datasets" / "tianji_full_body_rgbd"
GRID_DATA = ROOT / "datasets" / "tianji_cvg25_grid_rgbd"
NBV_METHODS = ("information", "random", "diversity", "custom")
BOARD_POSE_METHOD = "crv_board_pose"
BOARD_POSE_VARIANTS = ("crv_board_pose_quality", "crv_board_pose_anneal", "crv_board_pose_quality_anneal",
                       ONLINE_METHOD)
BOARD_POOL_IDS = range(12000, 12192)
DEPTH_PLANE_METHOD = "depth_plane"
ARM_METHODS = (*NBV_METHODS, BOARD_POSE_METHOD, *BOARD_POSE_VARIANTS, DEPTH_PLANE_METHOD)
DEFAULT_GRID_METHODS = ("cvg25_grid", "cvg25_nbv")
GRID_METHODS = (*DEFAULT_GRID_METHODS, "cvg25_dvqf")
RGBD_METHODS = GRID_METHODS
METHODS = (*ARM_METHODS, *RGBD_METHODS, "dvqf")
DEFAULT_RESULTS = ROOT / "results" / "tianji"
BOOTSTRAP = 5
HOLDOUT = 6
VALIDATION_DEPTH_FRAMES = 5


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def default_budget(method):
    return 48 if method in (*RGBD_METHODS, "dvqf", DEPTH_PLANE_METHOD, BOARD_POSE_METHOD, *BOARD_POSE_VARIANTS) else 12


def board_variant_pool(robot, seed):
    from experiments.board_factorial.pool import build_pool
    # The research catalogue uses 2000..2191. Preserve its order while reserving
    # a separate block from the workbench's historical 48-pose arm catalogue.
    return [replace(view, id=view_id) for view_id, view in
            zip(BOARD_POOL_IDS, build_pool(robot, seed), strict=True)]


def board_quality_predictor(args, source):
    from experiments.board_factorial.quality import MODEL, decode_model, predict
    path = getattr(args, "board_quality_model_path", None) or os.environ.get("HAND_EYE_BOARD_QUALITY_MODEL")
    recorded_hashes = []
    if source.backend == "replay":
        if source.board_quality_model_sha256:
            recorded_hashes.append(source.board_quality_model_sha256)
        trial = source.dataset.parent.parent
        config_path = trial / "run_config.json"
        if config_path.is_file():
            recorded = json.loads(config_path.read_text(encoding="utf-8-sig")).get("board_quality_model")
            if recorded:
                recorded_hashes.append(recorded["sha256"])
                path = path or trial / recorded["file"]
    raw = Path(path or MODEL).read_bytes()
    digest = sha256(raw).hexdigest()
    if any(expected != digest for expected in recorded_hashes):
        raise ValueError("多角点质量模型与实时采图时的模型指纹不一致。")
    return partial(predict, model=decode_model(raw)), digest


class CameraSource:
    def __init__(self, backend, dataset, scene_seed, camera=None, depth=False, grid=False, comparison=False,
                 native=False, board_variant=False, robot_version=None, validation_budget=None, plane_method=False):
        from .kinematics import RobotModel, T_FLANGE_CAMERA, T_BASE_BOARD
        self.camera = camera
        self.expected_image_size = None
        self.native = native
        self.depth_enabled = depth
        self.last_depth = None
        self.validation_rows = {}
        self.validation_camera = dict(K=K.tolist(), distortion_coefficients=[], image_size=list(IMAGE_SIZE))
        depth_keys = ("depth_type", "depth_unit", "rgb_depth_registered", "depth_synchronized")
        self.dataset = Path(dataset)
        manifest = self.dataset / "manifest.json"
        if backend == "auto":
            backend = "replay" if manifest.is_file() else "pinhole"
        self.backend = backend
        self.appearance = None
        self.appearance_sha256 = None
        self.seed = scene_seed
        self.model = get_robot_version(robot_version)
        if camera is not None and getattr(camera, "model", self.model) != self.model:
            raise ValueError(f"实时相机的场景与所选 {self.model.version} 机械臂不匹配。")
        self.robot = RobotModel(robot_version=self.model)
        self.grid_views = []
        self.annealed_commands = {}
        self.annealed_methods = {}
        self.native_commands = {}
        self.fixed_test_ids = None
        self.validation_budget = HOLDOUT if validation_budget is None else validation_budget
        if not 1 <= self.validation_budget <= 48:
            raise ValueError("验证拍数应为 1 至 48。")
        self.truth = self.board = None
        if backend == "replay":
            data = json.loads(manifest.read_text(encoding="utf-8-sig"))
            for key in (*depth_keys, *tuple(self.validation_camera)):
                if key in data:
                    self.validation_camera[key] = data[key]
            self.validation_rows = {int(view["id"]): view for view in data["views"]}
            if not self.model.matches(data):
                raise ValueError(f"图库与当前选择的 {self.model.version} 机械臂不匹配：{self.dataset}")
            self.appearance = data.get("appearance")
            self.appearance_sha256 = data.get("appearance_urdf_sha256")
            combined = data.get("acquisition") == "method_comparison"
            if board_variant and not combined:
                raise ValueError("此方法需要含 192 个多朝向候选指令的配对实验图库。")
            self.board_quality_model_sha256 = data.get("board_quality_model_sha256")
            self.recorded_online_rule = data.get("online_quality_rule")
            self.recorded_online_history = data.get("online_quality_history")
            if board_variant:
                self.seed = data["seed"]
            if native and (not combined or "dvqf" not in data.get("methods", [])):
                raise ValueError("原生 DVQF 需要含该策略实际运动指令的图库，请重新采图或选择对应记录。")
            if not combined and (data.get("acquisition") == "cvg25_grid") != grid:
                raise ValueError("CVG25 两种选点方法共用 RGB-D 网格数据，其他方法使用常规视点数据。请检查 --dataset。")
            self.images = {}
            self.depths = {}
            self.measured_poses = {}
            if depth:
                if data.get("depth_type") != "distance_to_image_plane" or data.get("depth_unit") != "m":
                    raise ValueError("所选方法需要每帧同步的轴向深度图（米），请选择天机 RGB-D 数据集。")
                if not native and not plane_method:
                    self.base_reference = np.asarray(data.get("reference_point_base"), dtype=float)
                    if self.base_reference.shape != (3,) or not np.isfinite(self.base_reference).all():
                        raise ValueError("CVG25 需要图库提供板中心在基座系下的三维坐标。")
            self.views = []
            self.fixed_test_ids = data.get("holdout_ids")
            if self.fixed_test_ids is not None:
                if len(set(self.fixed_test_ids)) != len(self.fixed_test_ids):
                    raise ValueError("图库包含重复的验证视点。")
                if validation_budget is None:
                    self.validation_budget = len(self.fixed_test_ids)
                if not 1 <= self.validation_budget <= len(self.fixed_test_ids):
                    raise ValueError(f"图库仅有 {len(self.fixed_test_ids)} 个独立验证视点，请采集所需的验证照片。")
            for v in data["views"]:
                view = Candidate(int(v["id"]), np.array(v["q"]), np.array(v["T_base_gripper"]))
                role = v.get("role")
                if role == "board_variant":
                    if not board_variant:
                        continue
                    self.views.append(view)
                elif board_variant and role not in ("holdout", "annealed"):
                    continue
                elif role == "dvqf":
                    if not native:
                        continue
                    self.native_commands[view.id] = view
                elif native and view.id not in self.fixed_test_ids:
                    continue
                elif role == "annealed":
                    recorded_method = v.get("method")
                    if not board_variant or recorded_method not in BOARD_POSE_VARIANTS:
                        continue
                    self.annealed_commands[view.id] = view
                    self.annealed_methods[view.id] = recorded_method
                elif role == "observation":
                    # Older mixed banks also contain retired single-point commands.
                    continue
                elif combined and ((grid and view.id >= 2000) or (not grid and 1000 <= view.id < 2000)):
                    continue
                elif grid and view.id >= 1000:
                    self.grid_views.append(view)
                else:
                    self.views.append(view)
                if "image" in v:
                    self.images[view.id] = self.dataset / v["image"]
                    if depth and "depth" in v:
                        self.depths[view.id] = self.dataset / v["depth"]
                    if "T_measured" in v:
                        self.measured_poses[view.id] = np.array(v["T_measured"])
                    elif board_variant:
                        raise ValueError(f"多角点实时记录缺少视点 {view.id} 的实测 TCP 位姿。")
            if board_variant:
                recorded_pool = {v.id: v for v in self.views if v.id not in self.fixed_test_ids}
                if recorded_pool.keys() != set(BOARD_POOL_IDS):
                    raise ValueError("该图库缺少完整的 192 个多朝向候选指令，请用所选方法重新采图。")
                for command in board_variant_pool(self.robot, self.seed):
                    saved = recorded_pool[command.id]
                    if not (np.allclose(command.q, saved.q, rtol=0, atol=1e-8) and
                            np.allclose(command.T_base_gripper, saved.T_base_gripper, rtol=0, atol=1e-8)):
                        raise ValueError(f"视点 {command.id} 的关节指令或 TCP 与采图时的候选清单不一致。")
            truth_file = self.dataset / "truth.json"
            if truth_file.is_file():
                truth = json.loads(truth_file.read_text(encoding="utf-8-sig"))
                self.truth = np.asarray(truth["T_gripper_camera"], dtype=float)
                if "T_base_board" in truth:
                    self.board = np.asarray(truth["T_base_board"], dtype=float)
            self.label = ("Isaac RTX replay" if data.get("source") == "isaac-rtx" or self.truth is not None
                          else "Recorded camera replay")
        else:
            if camera is None:
                self.validation_camera.update(depth_type="distance_to_image_plane", depth_unit="m",
                                              rgb_depth_registered=True, depth_synchronized=True)
            else:
                self.validation_camera.update({key: getattr(camera, key) for key in depth_keys if hasattr(camera, key)})
                for key in ("K", "distortion_coefficients", "image_size"):
                    if getattr(camera, key, None) is not None:
                        self.validation_camera[key] = np.asarray(getattr(camera, key)).tolist()
            if camera is not None:
                self.appearance = self.model.appearance_path.name
                self.appearance_sha256 = self.model.appearance_sha256
            if camera is None:
                self.truth, self.board = T_FLANGE_CAMERA, T_BASE_BOARD
            elif callable(getattr(camera, "truth", None)):
                poses = camera.truth()
                if poses is not None:
                    self.truth, self.board = poses
            if depth and not native and not plane_method:
                # CVG25 registers to one independently surveyed point on the fixture.
                reference = getattr(camera, "reference_point_base", None)
                if reference is None and (camera is None or (backend == "isaac-live" and self.truth is not None)):
                    centre = [BOARD_SIZE_M[0] / 2, BOARD_SIZE_M[1] / 2, 0., 1.]
                    reference = (T_BASE_BOARD @ centre)[:3]
                self.base_reference = np.asarray(reference, dtype=float)
                if self.base_reference.shape != (3,) or not np.isfinite(self.base_reference).all():
                    raise ValueError("CVG25 需要相机适配器提供实测板心基座坐标 reference_point_base。")
            count = max(40, self.validation_budget)
            self.views = [Candidate(i, q, self.robot.flange(q)) for i, q in
                          enumerate(self.robot.candidates(count=count, seed=scene_seed))]
            if comparison or board_variant:
                self.fixed_test_ids = np.random.default_rng(scene_seed).permutation(count)[:self.validation_budget].tolist()
                self.views = [self.views[i] for i in self.fixed_test_ids]
                if board_variant:
                    self.views.extend(board_variant_pool(self.robot, scene_seed))
                elif not grid and not native:
                    poses = self.robot.candidates(count=48, seed=np.random.SeedSequence([scene_seed, 8317]))
                    self.views.extend(Candidate(2000+i, q, self.robot.flange(q)) for i, q in enumerate(poses))
            if grid:
                from .cvg25_views import grid_views
                self.grid_views = grid_views(self.robot)
            self.label = ("Pinhole simulation" if camera is None else
                          "Isaac RTX live" if self.truth is not None else "Live camera")
        all_views = [*self.views, *self.grid_views]
        if len({v.id for v in all_views}) != len(all_views):
            raise ValueError("Duplicate view ID in dataset")
        if grid and (not self.grid_views or len(self.views) < self.validation_budget):
            raise ValueError("缺少固定网格数据或独立测试视点。")

    def register_annealed_view(self, view, method):
        if self.backend == "replay":
            saved = self.annealed_commands.get(view.id)
            if (saved is None or self.annealed_methods[view.id] != method
                    or not np.allclose(saved.q, view.q, atol=1e-8, rtol=0)
                    or not np.allclose(saved.T_base_gripper, view.T_base_gripper, atol=1e-8, rtol=0)):
                raise ValueError(f"图库缺少匹配的连续位姿 {view.id}，请选原配置或重新采图。")
        elif self.camera is not None and hasattr(self.camera, "register_annealed_view"):
            self.camera.register_annealed_view(view, method)

    def capture(self, view, *, validation_frames=0):
        if self.backend == "replay":
            if self.native and view.id >= 10000:
                saved = self.native_commands.get(view.id)
                if saved is None or not np.allclose(view.q, saved.q, rtol=0, atol=2e-5):
                    raise ValueError(f"DVQF 指令与录像中的视点 {view.id} 不符，请用原配置回放。")
            if view.id not in self.images:
                raise ValueError(f"这份实时采图记录没有拍摄视点 {view.id}。按原配置复算，或选用完整图库。")
            if self.depth_enabled and not validation_frames and view.id in self.depths:
                self.last_depth = np.load(self.depths[view.id], allow_pickle=False)
            else:
                self.last_depth = None
            raw = np.fromfile(self.images[view.id], dtype=np.uint8)
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if bgr is None:
                raise OSError(f"Cannot decode {self.images[view.id]}")
            if view.id in self.measured_poses:
                view = Candidate(view.id, view.q, self.measured_poses[view.id])
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), view
        if self.camera is not None:
            if validation_frames and hasattr(self.camera, "acquire_depth_view"):
                image, pose = self.camera.acquire_depth_view(view, validation_frames)
            elif validation_frames and hasattr(self.camera, "acquire_validation_depth"):
                image, pose = self.camera.acquire_validation_depth(view.q, validation_frames)
            elif hasattr(self.camera, "acquire_view"):
                image, pose = self.camera.acquire_view(view)
            else:
                image, pose = self.camera.acquire(view.q)
            if self.expected_image_size and np.shape(image)[:2] != self.expected_image_size[::-1]:
                raise ValueError(f"相机实拍分辨率 {np.shape(image)[:2][::-1]} 与在线标定配置 "
                                 f"{self.expected_image_size} 不一致。")
            if self.depth_enabled:
                self.last_depth = getattr(self.camera, "last_depth", None)
            return image, Candidate(view.id, view.q, pose)
        # Paired annealing uses different manifest IDs for each policy's continuous
        # commands. The same pose at the same attempt must get the same sensor noise.
        noise_id = view.id - 200000 if 300000 <= view.id < 320000 else view.id
        rng = np.random.default_rng([self.seed, noise_id])
        board_in_camera = np.linalg.inv(view.T_base_gripper @ self.truth) @ self.board
        if self.depth_enabled and not validation_frames:
            self.last_depth = render_board_depth(board_in_camera)
        return render_board(board_in_camera, rng=rng), view

    def validation_depths(self, view, count):
        """Return only recorded exposures, in acquisition order, with their available metadata."""
        if not count:
            return (), [], {}
        if self.backend == "replay":
            row = self.validation_rows[view.id]
            files = row.get("depth_frames", [row["depth"]] if row.get("depth") else [])
            if not isinstance(files, list):
                raise ValueError("录像的深度帧列表格式错误")
            paths = [(self.dataset / name).resolve() for name in files[:count]]
            if (len(paths) != len(set(paths)) or any(not p.is_relative_to(self.dataset.resolve())
                                                      or not p.is_file() for p in paths)):
                raise ValueError("录像中的验证深度文件缺失、重复或不在图库内")
            meta = row.get("depth_frame_metadata", [])
            if meta and len(meta) != len(files):
                raise ValueError("录像的深度帧与元数据数量不符")
            flags = {k: row[k] for k in ("stationary", "synchronized", "depth_synchronized",
                                         "rgb_depth_registered") if k in row}
            return paths, meta[:count], flags
        if self.camera is not None:
            frames = getattr(self.camera, "last_validation_depths", ())
            if not len(frames) and getattr(self.camera, "last_depth", None) is not None:
                frames = (self.camera.last_depth,)
            meta = getattr(self.camera, "last_validation_depth_metadata", ())
            if len(meta) and len(meta) != len(frames):
                raise ValueError("相机返回的深度帧与元数据数量不符")
            return frames[:count], list(meta[:count]), {}
        board_in_camera = np.linalg.inv(view.T_base_gripper @ self.truth) @ self.board
        return (render_board_depth(board_in_camera) for _ in range(count)), [], {"source": "deterministic_pinhole"}


def measure(view, image):
    d = detect_board(image)
    return Observation(view, d.T_camera_board, d.object_points, d.image_points, d.corner_ids, d.reprojection_rmse_px)


def board_pose(grips, X, boards):
    poses = grips @ X @ boards
    u, _, vt = np.linalg.svd(poses[:, :3, :3].sum(axis=0))
    u[:, -1] *= np.linalg.det(u @ vt)
    Y = np.eye(4)
    Y[:3, :3] = u @ vt
    Y[:3, 3] = poses[:, :3, 3].mean(axis=0)
    return Y


def fit(observations):
    grips = np.stack([o.view.T_base_gripper for o in observations])
    boards = np.stack([o.T_camera_board for o in observations])
    X = estimate_handeye(grips, boards)
    return X, board_pose(grips, X, boards)


def measure_center(obs, depth):
    center = obs.image_points[obs.corner_ids == BOARD_CENTER_ID]
    if not len(center):
        raise ValueError("未检测到板中心角点 ID 17")
    if depth is None or depth.shape != IMAGE_SIZE[::-1]:
        raise ValueError("缺少与 RGB 同分辨率的同步深度图")
    u, v = np.rint(center[0]).astype(int)
    if not (0 <= u < depth.shape[1] and 0 <= v < depth.shape[0]):
        raise ValueError("板中心角点超出深度图范围")
    z = float(depth[v, u])
    if not np.isfinite(z) or z <= 0:
        raise ValueError("板中心像素的轴向深度无效")
    return replace(obs, reference_pixel=center[0].copy(), reference_depth_m=z)


def measure_grid(view, image, depth):
    obj, uv, ids = detect_corners(image)
    obs = measure_center(Observation(view, None, obj, uv, ids, None), depth)
    # PnP supplies a board pose solely for the shared reprojection metric.
    try:
        detected = board_from_corners(obj, uv, ids)
    except ValueError:
        return obs
    return replace(obs, T_camera_board=detected.T_camera_board, reprojection_rmse_px=detected.reprojection_rmse_px)


def plane_corners(view, image, camera):
    # A metric plane needs only a board region. PnP is optional and supplies
    # a board coordinate frame solely for the separate RGB reprojection metric.
    obj, uv, ids = detect_corners(image, image_size=tuple(camera["image_size"]))
    try:
        pose = board_from_corners(obj, uv, ids, camera_matrix=np.asarray(camera["K"], dtype=float),
                                  distortion=camera.get("distortion_coefficients"))
    except ValueError:
        return Observation(view, None, obj, uv, ids, None)
    return Observation(view, pose.T_camera_board, obj, uv, ids, pose.reprojection_rmse_px)


def validation_errors(observations, X, Y, camera=None):
    """Evaluate the same measured corners for every checkpoint. No held-out pose fitting."""
    frames = []
    sum_squared = 0.0
    corner_count = 0
    for o in observations:
        if camera is None:
            uv, depth = project(o.view.T_base_gripper, X, Y, o.object_points)
        else:
            T = np.linalg.solve(o.view.T_base_gripper @ X, Y)
            depth = (o.object_points @ T[:3, :3].T + T[:3, 3])[:, 2]
            distortion = np.asarray(camera.get("distortion_coefficients", []), dtype=float)
            projected, _ = cv2.projectPoints(o.object_points, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3],
                                             np.asarray(camera["K"], dtype=float), distortion if distortion.size else None)
            uv = projected.reshape(-1, 2)
        if (depth <= 0).any() or not np.isfinite(depth).all() or not np.isfinite(uv).all():
            return None, []
        squared = float(np.sum((uv - o.image_points) ** 2))
        count = len(o.image_points)
        if not count or not np.isfinite(squared):
            return None, []
        frames.append(dict(view_id=o.view.id, corners=count, rmse_px=float(np.sqrt(squared / count))))
        sum_squared += squared
        corner_count += count
    return (float(np.sqrt(sum_squared / corner_count)) if corner_count else None), frames


def reprojection_rmse(observations, X, Y):
    return validation_errors(observations, X, Y)[0]


class Episode:
    """A discrete, nonrepeating action space; failures consume one acquisition."""
    def __init__(self, source, budget, seed, solver="park", *, observed_corner_weights=None, validation_budget=None,
                 depth_frames=VALIDATION_DEPTH_FRAMES):
        self.source = source
        self.solver = solver
        self.observed_corner_weights = observed_corner_weights
        self.depth_scale = None
        self.depth_frames = depth_frames
        self.planes = []
        self.plane_geometry = None
        self.depth_records = []
        if validation_budget is None:
            validation_budget = getattr(source, "validation_budget", HOLDOUT)
        if validation_budget < 1 or validation_budget > len(source.views):
            raise ValueError(f"验证预算 {validation_budget} 超出可用视点数 {len(source.views)}。")
        if getattr(source, "fixed_test_ids", None) is not None:
            by_id = {v.id: v for v in source.views}
            reserved = set(source.fixed_test_ids)
            if validation_budget > len(reserved) or not reserved.issubset(by_id):
                raise ValueError("图库缺少请求的独立验证视点。")
            self.test = [by_id[i] for i in source.fixed_test_ids[:validation_budget]]
            train_views = [view for view in source.views if view.id not in reserved]
            pool = source.grid_views or [train_views[i] for i in np.random.default_rng(seed).permutation(len(train_views))]
        else:
            permutation = np.random.default_rng(seed).permutation(len(source.views))
            self.test = [source.views[i] for i in permutation[:validation_budget]]
            pool = source.grid_views or [source.views[i] for i in permutation[validation_budget:]]
        self.pool = {view.id: view for view in pool}
        if solver == "dvqf":
            self.pool.clear()
            if not 1 <= budget <= 48:
                raise ValueError("DVQF acquisition budget must be between 1 and 48")
        elif not 1 <= budget <= len(self.pool):
            raise ValueError(f"Budget must be in [1, {len(self.pool)}]")
        self.budget = budget
        self.observations = []
        self.attempts = []
        self.estimates = []
        self.depth_fits = []
        self.acquired_views = []
        self.X = self.Y = None
        self.last_image = None

    def state(self):
        if self.X is None:
            raise ValueError("Insufficient independent measurements for a policy decision")
        return State(tuple(self.observations), tuple(self.pool.values()), self.X.copy(),
                     self.Y.copy() if self.Y is not None else None,
                     self.budget - len(self.attempts))

    def step(self, action, *, dvqf_phase=None, image_folder=None):
        if len(self.attempts) >= self.budget:
            raise ValueError("Acquisition budget exhausted")
        if not isinstance(action, (int, np.integer)) or action not in self.pool:
            raise ValueError(f"Choose an available view ID; received {action!r}")
        candidate = self.pool.pop(action)
        if self.solver == DEPTH_PLANE_METHOD:
            image, view = self.source.capture(candidate, validation_frames=self.depth_frames)
            depths, frame = capture_depth_record(self.source, view, self.depth_frames, image_folder)
            self.depth_records.append(frame)
        else:
            image, view = self.source.capture(candidate)
        self.acquired_views.append(view)
        self.last_image = image
        record = {"attempt": len(self.attempts) + 1, "view_id": view.id, "success": False, "fit_updated": False,
                  "corners": 0, "reason": ""}
        try:
            if self.solver == DEPTH_PLANE_METHOD:
                from .depth_plane import observe_plane
                obs = plane_corners(view, image, self.source.validation_camera)
                frame.update(success=True, image_points=obs.image_points.tolist())
                record["corners"] = len(obs.corner_ids)
                plane = observe_plane(frame, depths, self.source.validation_camera)
                self.planes.append(plane)
            elif self.solver == "dvqf":
                from .dvqf_observations import measure_dvqf
                obs = measure_dvqf(view, image, self.source.last_depth, dvqf_phase)
            elif self.source.grid_views:
                obs = measure_grid(view, image, self.source.last_depth)
            else:
                obs = measure(view, image)
            record["corners"] = len(obs.corner_ids)
            if self.solver == "cvg25" and not self.source.grid_views:
                obs = measure_center(obs, self.source.last_depth)
        except (ValueError, OSError, EOFError) as exc:
            record["reason"] = str(exc)
            if self.solver == DEPTH_PLANE_METHOD:
                frame.update(success=False, reason=str(exc))
        else:
            if self.observed_corner_weights is not None:
                weights, diagnostics = self.observed_corner_weights(image, obs.corner_ids)
                weights = np.asarray(weights, dtype=float)
                if (weights.shape != (len(obs.corner_ids),) or not np.isfinite(weights).all()
                        or np.any(weights <= 0)):
                    raise ValueError("Expected positive finite inverse variances for all measured corners")
                obs = replace(obs, corner_weights=weights)
                record["post_capture_quality"] = dict(corner_ids=obs.corner_ids.tolist(),
                                                       weights=weights.tolist(), diagnostics=diagnostics)
            self.observations.append(obs)
            record["success"] = True
            if len(self.observations) >= 3:
                try:
                    if self.solver == "cvg25":
                        grips = np.stack([o.view.T_base_gripper for o in self.observations])
                        if self.source.grid_views and self.X is None:
                            # Actual TCP poses have small FK/IK round-off even on a straight grid line.
                            tool_points = np.einsum("nji,nj->ni", grips[:, :3, :3],
                                                    self.source.base_reference - grips[:, :3, 3])
                            spread = np.linalg.svd(tool_points - tool_points.mean(axis=0), compute_uv=False)
                            if spread[1] / np.sqrt(len(grips)) <= 1e-4:
                                raise ValueError("等待非共线的有效网格点对")
                        X, scale, _ = fit_rgbd(grips, [o.reference_pixel for o in self.observations],
                                                 [o.reference_depth_m for o in self.observations],
                                                 self.source.base_reference, K)
                        posed = [o for o in self.observations if o.T_camera_board is not None]
                        if posed:
                            self.Y = board_pose(np.stack([o.view.T_base_gripper for o in posed]), X,
                                                np.stack([o.T_camera_board for o in posed]))
                        self.X, self.depth_scale = X, scale
                    elif self.solver == DEPTH_PLANE_METHOD:
                        from .depth_plane import fit_planes
                        X, scale, geometry = fit_planes(self.planes)
                        posed = [o for o in self.observations if o.T_camera_board is not None]
                        Y = board_pose(np.stack([o.view.T_base_gripper for o in posed]), X,
                                       np.stack([o.T_camera_board for o in posed])) if posed else None
                        self.X, self.Y, self.depth_scale, self.plane_geometry = X, Y, scale, geometry
                    elif self.solver == "dvqf":
                        from .dvqf import fit_dvqf
                        self.X, self.Y = fit_dvqf(self.observations)
                    elif self.solver == "board_reprojection":
                        from .crv_board_pose import refine
                        X, Y = fit(self.observations)
                        self.X, self.Y = refine(self.observations, X, Y, K)
                    else:
                        self.X, self.Y = fit(self.observations)
                    record["fit_updated"] = True
                except ValueError as exc:
                    record["reason"] = str(exc)
        self.attempts.append(record)
        self.estimates.append(None if self.X is None else (self.X.copy(), None if self.Y is None else self.Y.copy()))
        self.depth_fits.append((self.depth_scale, self.plane_geometry))
        return record


def policy_named(name):
    if name == "custom":
        return importlib.import_module("my_policy").select_next
    return {"random": random_view, "diversity": diverse_view, "information": information_view}[name]


def resolve_method(args):
    """Interpret the independent method selector and explicit legacy CLI combinations."""
    method = getattr(args, "method", None)
    policy = getattr(args, "policy", None)
    solver = getattr(args, "solver", None)
    if method and (policy or solver):
        raise ValueError("--method 已指定完整实验方法，不能同时指定 --policy 或 --solver。")
    if method == "dvqf":
        return method, "dvqf_native", "dvqf"
    if method == DEPTH_PLANE_METHOD:
        return method, "diversity", DEPTH_PLANE_METHOD
    if method == BOARD_POSE_METHOD:
        return method, "board_pose_information", "board_reprojection"
    if method in BOARD_POSE_VARIANTS:
        return method, method, "board_reprojection"
    if method == "cvg25_dvqf":
        return method, "dvqf_grid_score", "cvg25"
    if method == "cvg25_nbv":
        return method, "rgbd_joint_information", "cvg25"
    if method == "cvg25_grid" or (method is None and solver == "cvg25" and not policy):
        return "cvg25_grid", "fixed_grid", "cvg25"
    if solver == "cvg25":
        return "legacy_mixed", policy, solver
    name = method or policy or "information"
    if name not in NBV_METHODS:
        raise ValueError(f"Unknown method {name!r}")
    return name, name, "park"


def save_image(path, image):
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Cannot encode image for {path}")
    encoded.tofile(path)


def capture_depth_record(source, view, count, image_folder):
    frame = dict(id=view.id, T_base_gripper=view.T_base_gripper.tolist(), depth_files=[],
                 requested_depth_frames=count, recorded_depth_frames=0)
    values = []
    if not count:
        return values, frame
    try:
        depths, metadata, flags = source.validation_depths(view, count)
        frame.update(flags, depth_frame_metadata=metadata)
        for index, item in enumerate(depths, start=1):
            value = np.load(item, mmap_mode="r", allow_pickle=False) if isinstance(item, Path) else item
            if image_folder is not None:
                dest = image_folder / f"depth_{view.id:03d}_{index:03d}.npy"
                if isinstance(item, Path):
                    copyfile(item, dest)
                else:
                    np.save(dest, value, allow_pickle=False)
                frame["depth_files"].append(dest.relative_to(image_folder.parent).as_posix())
            values.append(value)
    except (ValueError, TypeError, OSError, EOFError) as exc:
        frame["depth_capture_error"] = str(exc)
    frame["recorded_depth_frames"] = len(values)
    return values, frame


def capture_validation(source, views, folder, count=0):
    image_folder = folder / "validation_images"
    image_folder.mkdir()
    tested, failed, records = [], [], []
    for candidate in views:
        image, view = source.capture(candidate, validation_frames=count)
        path = image_folder / f"view_{view.id:03d}.png"
        save_image(path, image)
        _, entry = capture_depth_record(source, view, count, image_folder)
        entry.update(image=path.relative_to(folder).as_posix(), q=view.q.tolist())
        try:
            observation = plane_corners(view, image, source.validation_camera) if count else measure(view, image)
            if count:
                entry["image_points"] = observation.image_points.tolist()
                entry["depth_region_detected"] = len(observation.image_points) >= 3
                if observation.T_camera_board is None:
                    raise ValueError("角点不足或无法拟合有效的 RGB 板位姿")
        except ValueError as exc:
            failed.append(dict(id=view.id, reason=str(exc)))
            entry.update(success=False, reason=str(exc))
        else:
            tested.append(observation)
            entry.update(success=True, corner_ids=observation.corner_ids.tolist(),
                         T_camera_board=observation.T_camera_board.tolist(),
                         image_points=observation.image_points.tolist(), object_points=observation.object_points.tolist())
        records.append(entry)
    validation = dict(source.validation_camera, requested_depth_frames_per_view=count, frames=records)
    write_json(folder / "validation_measurements.json", validation)
    return tested, failed, validation


def evaluate_checkpoints(episode, tested, folder, *, checkpoints=None):
    """Select the first updated fit attaining the lowest finite validation RMSE."""
    if checkpoints is None:
        checkpoints = []
    training_ids = []
    selected = None
    for row, estimate, depth_fit in zip(episode.attempts, episode.estimates, episode.depth_fits, strict=True):
        if row["success"]:
            training_ids.append(row["view_id"])
        row.update(heldout_rmse_px=None, translation_mm=None, rotation_deg=None)
        plane_method = episode.solver == DEPTH_PLANE_METHOD
        if estimate is not None:
            X, Y = estimate
            camera = episode.source.validation_camera if plane_method else None
            score, per_view = validation_errors(tested, X, Y, camera) if Y is not None else (None, [])
            row["heldout_rmse_px"] = score
            if episode.source.truth is not None:
                row["translation_mm"], row["rotation_deg"] = pose_error(X, episode.source.truth)
            if row["fit_updated"]:
                checkpoint = dict(attempt=row["attempt"], view_id=row["view_id"], training_ids=training_ids.copy(),
                                  T_gripper_camera=X.tolist(), T_base_board=None if Y is None else Y.tolist(),
                                  heldout_rmse_px=score, per_validation_view=per_view,
                                  translation_mm=row["translation_mm"], rotation_deg=row["rotation_deg"])
                if episode.solver == "cvg25" or plane_method:
                    checkpoint["depth_scale"] = depth_fit[0]
                if plane_method:
                    checkpoint["plane_geometry"] = depth_fit[1]
                checkpoints.append(checkpoint)
                if not plane_method and score is not None and (selected is None or score < selected["heldout_rmse_px"]):
                    selected = checkpoint
    write_json(folder / "checkpoints.json", checkpoints)
    write_json(folder / "selected_calibration.json", selected)
    return selected


def run(args, camera=None):
    method, policy_name, solver = resolve_method(args)
    grid = method in RGBD_METHODS
    native = method == "dvqf"
    plane_method = method == DEPTH_PLANE_METHOD
    board_variant = method in BOARD_POSE_VARIANTS
    pose_method = solver == "board_reprojection"
    budget = args.budget if args.budget is not None else default_budget(method)
    validation_budget = getattr(args, "validation_budget", None)
    depth_frames = getattr(args, "validation_depth_frames", VALIDATION_DEPTH_FRAMES)
    if not isinstance(depth_frames, int) or depth_frames < 1:
        raise ValueError("每个验证视点的深度帧数须为正整数。")
    rgbd = solver == "cvg25" or native or plane_method
    model = get_robot_version(getattr(args, "robot_version", None))
    dataset = args.dataset or model.dataset_path(GRID_DATA if grid else DEFAULT_DATA)
    if pose_method and args.dataset is None:
        from .capture_cvg25_pairs import COMPARISON_DESTINATION
        dataset = model.dataset_path(COMPARISON_DESTINATION) / f"seed_{args.scene_seed}"
    backend = "pinhole" if (native or board_variant or plane_method) and args.backend == "auto" and not args.dataset else args.backend
    source = CameraSource(backend, dataset, args.scene_seed, camera, depth=rgbd, grid=grid,
                          comparison=(getattr(args, "comparison", False) or native or pose_method or plane_method or
                                      (not grid and validation_budget is not None and budget + validation_budget > 40)),
                          native=native, board_variant=board_variant, robot_version=model,
                          validation_budget=validation_budget, plane_method=plane_method)
    episode = Episode(source, budget, args.seed, solver, depth_frames=depth_frames)
    from .quality_history import prepare_history, read_history, save_history, validate_library_options
    validate_library_options(args, method == ONLINE_METHOD, source.backend == "replay")
    online = None
    library = None
    if grid:
        from .cvg25_views import grid_order
        planned_ids = grid_order(source.grid_views, budget)
        if method == "cvg25_nbv":
            from .cvg25_nbv import select_rgbd_view
    elif native:
        from .dvqf import DVQFPlanner
        planner = DVQFPlanner(source.robot)
    elif board_variant:
        from experiments.board_factorial.policy import ANNEAL_METHODS, ANNEAL_STEPS, QUALITY_METHODS, choose_variant
        quality, model_digest = (board_quality_predictor(args, source)
                                 if method in QUALITY_METHODS else (None, None))
        if method == ONLINE_METHOD:
            from experiments.board_factorial.online_quality import OnlineQuality, load_rule
            from .quality_library import CAPTURE_LABELS, condition_metadata, match_capture_condition
            capture_condition = None
            if source.backend != "replay":
                capture_condition = condition_metadata(source.backend, model, adapter=camera,
                                                      note=getattr(args, "condition_note", ""))
                source.expected_image_size = tuple(capture_condition["resolution"])
                source.label = CAPTURE_LABELS[capture_condition["backend"]]
            rule = getattr(args, "online_quality_rule", None)
            recorded = getattr(source, "recorded_online_rule", None)
            if source.backend == "replay" and recorded is None:
                raise ValueError("在线质量评估回放需要使用包含本轮启用规则的采图记录。")
            if rule is not None and recorded is not None and rule != recorded:
                raise ValueError("在线质量评估规则与实时采图时的规则不一致。")
            if recorded is not None:
                rule = recorded
            elif rule is None:
                rule = load_rule(model.online_quality_rule_path)
            if source.backend == "replay":
                history = read_history(source.dataset, source.recorded_online_history)
            elif getattr(args, "online_quality_input", None) is not None:
                # All seeds of one comparison see the same pre-experiment history.
                history = args.online_quality_input
                library = Path(args.quality_library)
            else:
                library, history = prepare_history(args, source.backend, model, condition=capture_condition)
            if library is not None:
                capture_condition = match_capture_condition(library, capture_condition)
            online = OnlineQuality(rule, history=history["samples"])
            quality = online.predict
    elif pose_method:
        from .crv_board_pose import choose
    else:
        policy = policy_named(policy_name)
    rng = np.random.default_rng([args.seed, 571])
    folder = args.output / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + method)
    images = folder / "images"
    images.mkdir(parents=True, exist_ok=False)
    if online is not None:
        history_record = save_history(folder, history)
        if library is not None:
            print(f"QUALITY_LIBRARY {library}", flush=True)
    print(f"Backend: {source.label}; output: {folder}", flush=True)
    if method == "cvg25_grid":
        write_json(folder / "acquisition_plan.json", {
            "policy": policy_name, "views": [
                {"id": i, "T_base_gripper": episode.pool[i].T_base_gripper.tolist(),
                 "q": episode.pool[i].q.tolist()} for i in planned_ids]})
    if board_variant:
        write_json(folder / "acquisition_plan.json", {
            "policy": method, "full_board": False, "scene_seed": source.seed,
            "views": [{"id": v.id, "q": v.q.tolist(), "T_base_gripper": v.T_base_gripper.tolist()}
                      for v in sorted(episode.pool.values(), key=lambda v: v.id)]})
    for index in range(budget):
        if pose_method:
            selection_start = perf_counter()
        if native:
            command, decision = planner.next_view(episode.observations, episode.X, episode.acquired_views)
            action = command.id
            episode.pool[action] = command
            decision.update(command_q=command.q.tolist(), command_T_base_tcp=command.T_base_gripper.tolist())
        elif board_variant:
            command, decision = choose_variant(method, episode.pool.values(), episode.observations,
                                               episode.X, episode.Y, K, source.robot, seed=args.seed,
                                               attempt=index + 1, full_board=False, attempted=episode.acquired_views,
                                               quality=quality)
            action = command.id
            if action not in episode.pool:
                source.register_annealed_view(command, method)
                episode.pool[action] = command
            decision.update(command_q=command.q.tolist(), command_T_base_tcp=command.T_base_gripper.tolist())
            if online is not None:
                online_prediction = online.before(command, episode.X, episode.Y, K)
                decision["online_quality"] = online_prediction
        elif pose_method:
            action, decision = choose(episode.pool.values(), episode.observations, episode.X, episode.Y, K)
        elif grid:
            if method == "cvg25_dvqf" and episode.X is not None:
                from .dvqf_grid import select_grid_view
                action, decision = select_grid_view(episode.pool.values(), episode.observations,
                                                    episode.X, episode.Y, source.base_reference)
            elif method == "cvg25_nbv" and episode.X is not None:
                action, decision = select_rgbd_view(episode.pool.values(), episode.observations,
                                                    episode.X, episode.depth_scale, source.base_reference, K)
            else:
                action = planned_ids[index]
                decision = {"selection_phase": "bootstrap" if episode.X is None else "fixed_grid",
                            "predicted_gain": None, "candidate_scores": []}
        elif len(episode.observations) < BOOTSTRAP or episode.X is None:
            action = next(iter(episode.pool))
        else:
            action = policy(episode.state(), rng)
        if pose_method:
            planning_ms = (perf_counter() - selection_start) * 1000
        if grid or native or pose_method:
            # Commit the selection before acquiring the chosen image or depth.
            with (folder / "decisions.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(dict(decision, attempt=index + 1, view_id=action), allow_nan=False) + "\n")
        row = episode.step(action, dvqf_phase=decision["selection_phase"] if native else None, image_folder=images)
        if online is not None:
            audit = online.after(online_prediction, row["success"], row["corners"],
                                 measured_tcp=episode.acquired_views[-1].T_base_gripper)
            with (folder / "online_quality.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(dict(audit, attempt=index + 1, view_id=action), allow_nan=False) + "\n")
        if pose_method:
            row["planning_ms"] = planning_ms
        if grid or native or pose_method:
            row["selection_phase"] = decision["selection_phase"]
        save_image(images / f"view_{action:03d}.png", episode.last_image)
        if rgbd and not plane_method and source.last_depth is not None:
            np.save(images / f"depth_{action:03d}.npy", source.last_depth, allow_pickle=False)
        if getattr(args, "progress_json", False):
            print("FRAME " + json.dumps(dict(row, budget=budget, q=episode.acquired_views[-1].q.tolist())), flush=True)
        else:
            print(f"Acquisition {row['attempt']}/{budget}, view {action}, {row['corners']} corners", flush=True)

    # Evaluation starts only after the final action, so even live evaluation poses
    # cannot affect the controller or its sequential observation stream.
    if online is not None:
        online.finish(episode.X, episode.Y, K)
        write_json(folder / "online_quality_samples.json", online.training_samples)
    tested, failed_test, validation = capture_validation(source, episode.test, folder, depth_frames if plane_method else 0)
    if plane_method:
        write_json(folder / "plane_observations.json", dict(camera=source.validation_camera, training=episode.depth_records))
    checkpoints = []
    selected = evaluate_checkpoints(episode, tested, folder, checkpoints=checkpoints)
    with (folder / "curve.csv").open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=episode.attempts[0])
        writer.writeheader()
        writer.writerows(episode.attempts)
    data = [{"id": o.view.id, "q": o.view.q.tolist(), "T_base_gripper": o.view.T_base_gripper.tolist(),
             "T_camera_board": None if o.T_camera_board is None else o.T_camera_board.tolist(), "corner_ids": o.corner_ids.tolist(),
             "object_points": o.object_points.tolist(), "image_points": o.image_points.tolist()}
            for o in episode.observations]
    if solver == "cvg25":
        for entry, observation in zip(data, episode.observations):
            entry.update(reference_pixel=observation.reference_pixel.tolist(),
                         reference_depth_m=observation.reference_depth_m,
                         depth_file=f"images/depth_{observation.view.id:03d}.npy")
    if native:
        for entry in data:
            entry["depth_file"] = f"images/depth_{entry['id']:03d}.npy"
    write_json(folder / "measurements.json", data)
    write_json(folder / "actions.json", [
        {"id": view.id, "q": view.q.tolist(), "T_base_gripper": view.T_base_gripper.tolist()}
        for view in episode.acquired_views
    ])
    last = episode.attempts[-1]
    summary = dict(**model.metadata(), base_frame="Link_Base",
                   appearance=source.appearance, appearance_urdf_sha256=source.appearance_sha256,
                   gripper_frame="TCP_Link_L", camera_frame="WristCamera (OpenCV optical)",
                   backend=source.label, method=method, policy=policy_name, solver=solver, budget=budget, seed=args.seed,
                   scene_seed=args.scene_seed if source.backend != "replay" else None, successes=len(data),
                   validation_budget=len(episode.test), selection=selected, heldout_ids=[v.id for v in episode.test],
                   validation_depth_frames=depth_frames if plane_method else 0,
                   heldout_successes=len(tested), heldout_failures=failed_test,
                   translation_mm=last["translation_mm"], rotation_deg=last["rotation_deg"],
                   heldout_rmse_px=last["heldout_rmse_px"], K=K.tolist(),
                   T_gripper_camera=None if episode.X is None else episode.X.tolist(),
                   T_base_board=None if episode.Y is None else episode.Y.tolist())
    if pose_method:
        summary.update(observation_model="ChArUco multi-corner PnP", candidate_geometry="multi-orientation arm poses",
                       candidate_count=len(episode.pool) + len(episode.acquired_views))
        if checkpoints:
            final_fit = checkpoints[-1]
            write_json(folder / "calibration.json", dict(
                method=method, gripper_frame=summary["gripper_frame"], camera_frame=summary["camera_frame"],
                attempt=final_fit["attempt"], training_ids=final_fit["training_ids"],
                T_gripper_camera=final_fit["T_gripper_camera"], T_base_board=final_fit["T_base_board"]))
    if board_variant:
        summary.update(candidate_count=len(BOARD_POOL_IDS), scene_seed=source.seed,
                       quality_scoring=method in QUALITY_METHODS or online is not None, board_quality_model_sha256=model_digest,
                       annealing=method in ANNEAL_METHODS,
                       annealing_steps=ANNEAL_STEPS if method in ANNEAL_METHODS else 0,
                       full_board=False)
    if online is not None:
        summary.update(online_quality_rule=online.rule, online_quality_triggered_at=online.triggered_at,
                       online_quality_history=history_record)
        if library is not None:
            summary.update(quality_library=str(library), quality_library_batch=folder.name,
                           quality_condition=capture_condition)
    if native or method == "cvg25_dvqf":
        summary.update(dvqf_upstream="Dec-twinkle/handeye_sim@32d081ca4bbdbd1fd9e0938bda8e6255778a9b96",
                       dvqf_protocol="board-frame mean wrist command" if native else "same TCP grid, CVG25 solver",
                       dvqf_frontend="ChArUco RGB-D" if native else "ChArUco RGB-D centre and history PnP")
    if solver == "cvg25":
        summary.update(reference_point_base=source.base_reference.tolist(), reference_corner_id=BOARD_CENTER_ID,
                       depth_type="distance_to_image_plane", depth_unit="m",
                       depth_scale_optimizer="Nelder-Mead", depth_scale_initial=1.0,
                       depth_scale=episode.depth_scale)
    if plane_method:
        geometry = episode.plane_geometry or {}
        summary["K"] = source.validation_camera["K"]
        summary["depth_plane"] = dict(training_views=len(episode.planes),
                                     training_depth_frames=sum(f["recorded_depth_frames"] for f in episode.depth_records),
                                     heldout_depth_frames=sum(f["recorded_depth_frames"] for f in validation["frames"]),
                                     depth_scale=episode.depth_scale,
                                     plane_normal_base=geometry.get("normal_base"), plane_offset_m=geometry.get("offset_base_m"))
        if checkpoints:
            final_fit = checkpoints[-1]
            write_json(folder / "calibration.json", dict(method=method, gripper_frame=summary["gripper_frame"],
                       camera_frame=summary["camera_frame"], attempt=final_fit["attempt"], training_ids=final_fit["training_ids"],
                       T_gripper_camera=final_fit["T_gripper_camera"], depth_scale=episode.depth_scale,
                       plane_normal_base=geometry["normal_base"], plane_offset_m=geometry["offset_base_m"]))
    write_json(folder / "summary.json", summary)
    if library is not None:
        from .quality_library import append_batch
        append_batch(library, folder, batch_id=folder.name)
    if selected is None and not (plane_method and episode.X is not None) and not getattr(args, "comparison", False):
        raise RuntimeError(f"Insufficient usable frames to evaluate; diagnostics saved to {folder}")
    print("RESULT " + str(folder.resolve()), flush=True)
    return folder


def main():
    from .quality_history import add_library_arguments
    parser = argparse.ArgumentParser(description=__doc__)
    add_robot_argument(parser)
    add_library_arguments(parser)
    parser.add_argument("--method", choices=METHODS, help="Independent acquisition and calibration method")
    parser.add_argument("--policy", choices=NBV_METHODS, help="Legacy view selection option")
    parser.add_argument("--solver", choices=("park", "cvg25"), help="Legacy solver option")
    parser.add_argument("--backend", choices=("auto", "pinhole", "replay", "isaac-live"), default="auto")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--budget", type=int, help="Acquisition attempts (48 for CRV and RGB-D methods, 12 for legacy NBV)")
    parser.add_argument("--validation-budget", type=int, help="1–48 independent validation captures (default 6 or recorded budget)")
    parser.add_argument("--validation-depth-frames", type=int, default=VALIDATION_DEPTH_FRAMES,
                        help="Stationary depth frames per training and validation pose for depth_plane (default 5)")
    parser.add_argument("--progress-json", action="store_true", help="Emit per-frame results for the desktop panel")
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--scene-seed", type=int, default=2023)
    parser.add_argument("--online-rule", type=Path, help="Candidate p and r thresholds")
    args = parser.parse_args()
    if args.online_rule:
        from experiments.board_factorial.online_quality import load_rule
        args.online_quality_rule = load_rule(args.online_rule)
    try:
        _, _, solver = resolve_method(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.backend == "isaac-live":
        from .isaac_scene import IsaacCamera
        with IsaacCamera(headless=True, depth=solver in ("cvg25", "dvqf", DEPTH_PLANE_METHOD),
                         robot_version=args.robot_version) as camera:
            run(args, camera)
    else:
        run(args)


if __name__ == "__main__":
    main()
