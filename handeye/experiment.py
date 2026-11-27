"""Run a budgeted, closed-loop eye-in-hand calibration experiment.

An action is one reachable joint configuration. Each acquisition delivers its
own wrist frame (RGB or RGB-D). Hold-out frames are processed after acquisition.
"""
import argparse
import csv
import importlib
import json
import os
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
from .kinematics import MODEL_ID, URDF_SHA256
from .model_geometry import APPEARANCE_PATH

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "datasets" / "tianji_full_body_rgbd"
GRID_DATA = ROOT / "datasets" / "tianji_cvg25_grid_rgbd"
NBV_METHODS = ("information", "random", "diversity", "custom")
BOARD_POSE_METHOD = "crv_board_pose"
BOARD_VARIANT_POLICIES = {
    "crv_board_pose_quality": "crv2023_quality",
    "crv_board_pose_anneal": "crv2023_anneal",
    "crv_board_pose_quality_anneal": "crv2023_quality_anneal",
}
BOARD_POSE_VARIANTS = tuple(BOARD_VARIANT_POLICIES)
BOARD_POOL_IDS = range(12000, 12192)
ARM_METHODS = (*NBV_METHODS, BOARD_POSE_METHOD, *BOARD_POSE_VARIANTS)
DEFAULT_GRID_METHODS = ("cvg25_grid", "cvg25_nbv")
GRID_METHODS = (*DEFAULT_GRID_METHODS, "cvg25_dvqf")
CRV_METHODS = ("crv2023", "crv2023_quality", "crv2023_anneal", "crv2023_quality_anneal")
RGBD_METHODS = (*GRID_METHODS, *CRV_METHODS)
METHODS = (*ARM_METHODS, *RGBD_METHODS, "dvqf")
DEFAULT_RESULTS = ROOT / "results" / "tianji"
BOOTSTRAP = 5
HOLDOUT = 6


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def default_budget(method):
    return 48 if method in (*RGBD_METHODS, "dvqf", BOARD_POSE_METHOD, *BOARD_POSE_VARIANTS) else 12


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
                 observation_views=False, native=False, board_variant=False):
        from .kinematics import RobotModel, T_FLANGE_CAMERA, T_BASE_BOARD
        self.camera = camera
        self.native = native
        self.depth_enabled = depth
        self.last_depth = None
        self.dataset = Path(dataset)
        manifest = self.dataset / "manifest.json"
        if backend == "auto":
            backend = "replay" if manifest.is_file() else "pinhole"
        self.backend = backend
        self.appearance = None
        self.appearance_sha256 = None
        self.seed = scene_seed
        self.robot = RobotModel()
        self.grid_views = []
        self.recorded_observation_views = {}
        self.annealed_commands = {}
        self.annealed_methods = {}
        self.native_commands = {}
        self.fixed_test_ids = None
        if backend == "replay":
            data = json.loads(manifest.read_text(encoding="utf-8-sig"))
            if data.get("model_id") != MODEL_ID or data.get("urdf_sha256") != URDF_SHA256:
                raise ValueError(f"Replay data in {self.dataset} does not match the active Tianji URDF")
            self.appearance = data.get("appearance")
            self.appearance_sha256 = data.get("appearance_urdf_sha256")
            combined = data.get("acquisition") == "method_comparison"
            if board_variant and not combined:
                raise ValueError("此方法需要含 192 个多朝向候选指令的配对实验图库。")
            self.board_quality_model_sha256 = data.get("board_quality_model_sha256")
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
                if (data.get("depth_type") != "distance_to_image_plane" or data.get("depth_unit") != "m"
                        or any("image" in v and "depth" not in v for v in data["views"])):
                    raise ValueError("所选方法需要每帧同步的轴向深度图（米），请选择天机 RGB-D 数据集。")
                if not native:
                    self.base_reference = np.asarray(data.get("reference_point_base"), dtype=float)
                    if self.base_reference.shape != (3,) or not np.isfinite(self.base_reference).all():
                        raise ValueError("CVG25 需要图库提供板中心在基座系下的三维坐标。")
            self.views = []
            if combined:
                self.fixed_test_ids = data["holdout_ids"]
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
                    if not (observation_views or board_variant) or (recorded_method in BOARD_POSE_VARIANTS) != board_variant:
                        continue
                    self.annealed_commands[view.id] = view
                    self.annealed_methods[view.id] = recorded_method
                elif v.get("role") == "observation":
                    if not observation_views:
                        continue
                    self.recorded_observation_views[view.id] = view
                elif combined and ((grid and view.id >= 2000) or (not grid and 1000 <= view.id < 2000)):
                    continue
                elif grid and view.id >= 1000:
                    self.grid_views.append(view)
                else:
                    self.views.append(view)
                if "image" in v:
                    self.images[view.id] = self.dataset / v["image"]
                    if depth:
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
            truth = json.loads((self.dataset / "truth.json").read_text(encoding="utf-8-sig"))
            self.truth = np.array(truth["T_gripper_camera"])
            self.board = np.array(truth["T_base_board"])
            self.label = "Isaac RTX replay"
        else:
            if camera is not None:
                self.appearance = APPEARANCE_PATH.name
                self.appearance_sha256 = sha256(APPEARANCE_PATH.read_bytes()).hexdigest()
            if depth and not native:
                # Known fixture centre, supplied to point registration in base coordinates.
                centre = [BOARD_SIZE_M[0] / 2, BOARD_SIZE_M[1] / 2, 0., 1.]
                self.base_reference = (T_BASE_BOARD @ centre)[:3]
            self.truth, self.board = (T_FLANGE_CAMERA, T_BASE_BOARD) if camera is None else camera.truth()
            self.views = [Candidate(i, q, self.robot.flange(q)) for i, q in
                          enumerate(self.robot.candidates(count=40, seed=scene_seed))]
            if comparison or board_variant:
                self.fixed_test_ids = np.random.default_rng(scene_seed).permutation(40)[:HOLDOUT].tolist()
                self.views = [self.views[i] for i in self.fixed_test_ids]
                if board_variant:
                    self.views.extend(board_variant_pool(self.robot, scene_seed))
                elif not grid and not native:
                    poses = self.robot.candidates(count=48, seed=np.random.SeedSequence([scene_seed, 8317]))
                    self.views.extend(Candidate(2000+i, q, self.robot.flange(q)) for i, q in enumerate(poses))
            if grid:
                from .cvg25_views import grid_views
                self.grid_views = grid_views(self.robot)
            self.label = "Isaac RTX live" if camera else "Pinhole simulation"
        all_views = [*self.views, *self.grid_views]
        if len({v.id for v in all_views}) != len(all_views):
            raise ValueError("Duplicate view ID in dataset")
        if grid and (not self.grid_views or len(self.views) < HOLDOUT):
            raise ValueError("缺少固定网格数据或独立测试视点。")

    def register_observation_views(self, views):
        if self.backend == "replay":
            recorded = self.recorded_observation_views
            if not recorded:
                raise ValueError("此图库缺少 CRV 2023 的观测目标候选，请使用该方法采集的图库或实时采图。")
            if recorded.keys() != {view.id for view in views}:
                raise ValueError("CRV 2023 重新生成的候选清单与采集时不同。请核对初始化和图库。")
            for view in views:
                command = recorded[view.id]
                if not (np.allclose(view.q, command.q, rtol=0, atol=1e-8)
                        and np.allclose(view.T_base_gripper, command.T_base_gripper, rtol=0, atol=1e-8)):
                    raise ValueError(f"CRV 2023 候选 {view.id} 的指令与记录不符。")
        elif self.camera is not None and hasattr(self.camera, "register_observation_views"):
            self.camera.register_observation_views(views)

    def register_annealed_view(self, view, method):
        if self.backend == "replay":
            saved = self.annealed_commands.get(view.id)
            if (saved is None or self.annealed_methods[view.id] not in (None, method)
                    or not np.allclose(saved.q, view.q, atol=1e-8, rtol=0)
                    or not np.allclose(saved.T_base_gripper, view.T_base_gripper, atol=1e-8, rtol=0)):
                raise ValueError(f"图库缺少匹配的连续位姿 {view.id}，请选原配置或重新采图。")
        elif self.camera is not None and hasattr(self.camera, "register_annealed_view"):
            self.camera.register_annealed_view(view, method)

    def capture(self, view):
        if self.backend == "replay":
            if self.native and view.id >= 10000:
                saved = self.native_commands.get(view.id)
                if saved is None or not np.allclose(view.q, saved.q, rtol=0, atol=2e-5):
                    raise ValueError(f"DVQF 指令与录像中的视点 {view.id} 不符，请用原配置回放。")
            if view.id not in self.images:
                raise ValueError(f"这份实时采图记录没有拍摄视点 {view.id}。按原配置复算，或选用完整图库。")
            if self.depth_enabled:
                self.last_depth = np.load(self.depths[view.id], allow_pickle=False)
            raw = np.fromfile(self.images[view.id], dtype=np.uint8)
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if bgr is None:
                raise OSError(f"Cannot decode {self.images[view.id]}")
            if view.id in self.measured_poses:
                view = Candidate(view.id, view.q, self.measured_poses[view.id])
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), view
        if self.camera is not None:
            if hasattr(self.camera, "acquire_view"):
                image, pose = self.camera.acquire_view(view)
            else:
                image, pose = self.camera.acquire(view.q)
            if self.depth_enabled:
                self.last_depth = self.camera.last_depth
            return image, Candidate(view.id, view.q, pose)
        rng = np.random.default_rng([self.seed, view.id])
        board_in_camera = np.linalg.inv(view.T_base_gripper @ self.truth) @ self.board
        if self.depth_enabled:
            self.last_depth = render_board_depth(board_in_camera)
        return render_board(board_in_camera, rng=rng), view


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


def reprojection_rmse(observations, X, Y):
    residuals = []
    for o in observations:
        uv, depth = project(o.view.T_base_gripper, X, Y, o.object_points)
        if (depth <= 0).any():
            return None
        residuals.extend(np.sum((uv - o.image_points) ** 2, axis=1))
    return float(np.sqrt(np.mean(residuals))) if residuals else None


class Episode:
    """A discrete, nonrepeating action space; failures consume one acquisition."""
    def __init__(self, source, budget, seed, solver="park"):
        self.source = source
        self.solver = solver
        self.depth_scale = self.registration_rmse_m = None
        permutation = np.random.default_rng(seed).permutation(len(source.views))
        self.test = [source.views[i] for i in permutation[:HOLDOUT]]
        pool = source.grid_views or [source.views[i] for i in permutation[HOLDOUT:]]
        if getattr(source, "fixed_test_ids", None) is not None:
            by_id = {v.id:v for v in source.views}
            self.test = [by_id[i] for i in source.fixed_test_ids]
            train_views = [view for view in source.views if view.id not in source.fixed_test_ids]
            pool = source.grid_views or [train_views[i] for i in np.random.default_rng(seed).permutation(len(train_views))]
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
        self.acquired_views = []
        self.X = self.Y = None
        self.last_image = None

    def state(self):
        if self.X is None:
            raise ValueError("Insufficient independent measurements for a policy decision")
        return State(tuple(self.observations), tuple(self.pool.values()), self.X.copy(), self.Y.copy(),
                     self.budget - len(self.attempts))

    def step(self, action, *, dvqf_phase=None):
        if len(self.attempts) >= self.budget:
            raise ValueError("Acquisition budget exhausted")
        if not isinstance(action, (int, np.integer)) or action not in self.pool:
            raise ValueError(f"Choose an available view ID; received {action!r}")
        image, view = self.source.capture(self.pool.pop(action))
        self.acquired_views.append(view)
        self.last_image = image
        record = {"attempt": len(self.attempts) + 1, "view_id": view.id, "success": False, "fit_updated": False,
                  "corners": 0, "pnp_rmse_px": None, "reason": ""}
        try:
            if self.solver == "dvqf":
                from .dvqf_observations import measure_dvqf
                obs = measure_dvqf(view, image, self.source.last_depth, dvqf_phase)
            elif self.source.grid_views:
                obs = measure_grid(view, image, self.source.last_depth)
            else:
                obs = measure(view, image)
            record.update(corners=len(obs.corner_ids), pnp_rmse_px=obs.reprojection_rmse_px)
            if self.solver == "cvg25" and not self.source.grid_views:
                obs = measure_center(obs, self.source.last_depth)
        except ValueError as exc:
            record["reason"] = str(exc)
        else:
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
                        X, scale, rmse = fit_rgbd(grips, [o.reference_pixel for o in self.observations],
                                                 [o.reference_depth_m for o in self.observations],
                                                 self.source.base_reference, K)
                        posed = [o for o in self.observations if o.T_camera_board is not None]
                        if posed:
                            self.Y = board_pose(np.stack([o.view.T_base_gripper for o in posed]), X,
                                                np.stack([o.T_camera_board for o in posed]))
                        self.X, self.depth_scale, self.registration_rmse_m = X, scale, rmse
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
    if method == BOARD_POSE_METHOD:
        return method, "board_pose_information", "board_reprojection"
    if method in BOARD_POSE_VARIANTS:
        return method, method, "board_reprojection"
    if method == "cvg25_dvqf":
        return method, "dvqf_grid_score", "cvg25"
    if method in ("cvg25_nbv", "crv2023"):
        return method, "rgbd_joint_information", "cvg25"
    if method in CRV_METHODS:
        return method, method, "cvg25"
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


def run(args, camera=None):
    method, policy_name, solver = resolve_method(args)
    grid = method in RGBD_METHODS
    crv = method in CRV_METHODS
    variant = crv and method != "crv2023"
    native = method == "dvqf"
    board_variant = method in BOARD_POSE_VARIANTS
    pose_method = solver == "board_reprojection"
    budget = args.budget if args.budget is not None else default_budget(method)
    rgbd = solver == "cvg25" or native
    dataset = args.dataset or (GRID_DATA if grid else DEFAULT_DATA)
    if pose_method and args.dataset is None:
        from .capture_cvg25_pairs import COMPARISON_DESTINATION
        dataset = COMPARISON_DESTINATION / f"seed_{args.scene_seed}"
    backend = "pinhole" if (crv or native or board_variant) and args.backend == "auto" and not args.dataset else args.backend
    source = CameraSource(backend, dataset, args.scene_seed, camera, depth=rgbd, grid=grid,
                          comparison=getattr(args, "comparison", False) or native or pose_method, observation_views=crv,
                          native=native, board_variant=board_variant)
    episode = Episode(source, budget, args.seed, solver)
    if grid:
        from .cvg25_views import grid_order
        if method in GRID_METHODS:
            planned_ids = grid_order(source.grid_views, budget)
        if method in ("cvg25_nbv", "crv2023"):
            from .cvg25_nbv import select_rgbd_view
        if crv:
            from .crv2023 import generate_observation_views, select_bootstrap_view
            if variant:
                from .crv_variants import select_variant_view
                quality_model_path = getattr(args, "quality_model_path", None) or os.environ.get("HAND_EYE_QUALITY_MODEL")
            attempted_commands = []
            plan = None
            pool_setup_ms = None
    elif native:
        from .dvqf import DVQFPlanner
        planner = DVQFPlanner(source.robot)
    elif board_variant:
        from experiments.board_factorial.policy import choose_variant
        from .crv_variants import ANNEAL_METHODS, ANNEAL_STEPS, QUALITY_METHODS
        board_policy = BOARD_VARIANT_POLICIES[method]
        quality, model_digest = (board_quality_predictor(args, source)
                                 if board_policy in QUALITY_METHODS else (None, None))
    elif pose_method:
        from .crv_board_pose import choose
    else:
        policy = policy_named(policy_name)
    rng = np.random.default_rng([args.seed, 571])
    folder = args.output / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + method)
    images = folder / "images"
    images.mkdir(parents=True, exist_ok=False)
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
        if crv or pose_method:
            selection_start = perf_counter()
        if native:
            command, decision = planner.next_view(episode.observations, episode.X, episode.acquired_views)
            action = command.id
            episode.pool[action] = command
            decision.update(command_q=command.q.tolist(), command_T_base_tcp=command.T_base_gripper.tolist())
        elif board_variant:
            command, decision = choose_variant(board_policy, episode.pool.values(), episode.observations,
                                               episode.X, episode.Y, K, source.robot, seed=args.seed,
                                               attempt=index + 1, full_board=False, attempted=episode.acquired_views,
                                               quality=quality)
            action = command.id
            if action not in episode.pool:
                source.register_annealed_view(command, method)
                episode.pool[action] = command
            decision.update(command_q=command.q.tolist(), command_T_base_tcp=command.T_base_gripper.tolist())
        elif pose_method:
            action, decision = choose(episode.pool.values(), episode.observations, episode.X, episode.Y, K)
        elif grid:
            if crv and episode.X is None:
                action, decision = select_bootstrap_view(episode.pool.values(), episode.observations,
                                                         source.base_reference)
            elif method == "cvg25_dvqf" and episode.X is not None:
                from .dvqf_grid import select_grid_view
                action, decision = select_grid_view(episode.pool.values(), episode.observations,
                                                    episode.X, episode.Y, source.base_reference)
            elif (method == "cvg25_nbv" or crv) and episode.X is not None:
                if crv and plan is None:
                    views, plan = generate_observation_views(source.robot, episode.X, episode.depth_scale,
                                                             source.base_reference, K, episode.observations,
                                                             attempted_commands)
                    pool_setup_ms = (perf_counter() - selection_start) * 1000
                    plan["frozen_after_attempt"] = index
                    write_json(folder / "acquisition_plan.json", plan)
                    if len(views) < budget - index:
                        raise ValueError(f"CRV 2023 生成 {len(views)} 个可达候选，剩余预算为 {budget - index}。"
                                         f"初始化与筛选结果已保存到 {folder / 'acquisition_plan.json'}。")
                    source.register_observation_views(views)
                    episode.pool = {view.id: view for view in views}
                    selection_start = perf_counter()
                if variant:
                    command, decision = select_variant_view(
                        method, source.robot, episode.pool.values(), episode.observations, episode.X,
                        episode.depth_scale, source.base_reference, K, seed=args.seed, attempt=index + 1,
                        plan=plan, attempted_views=attempted_commands, board_pose=episode.Y,
                        quality_model_path=quality_model_path)
                    action = command.id
                    if action not in episode.pool:
                        source.register_annealed_view(command, method)
                        episode.pool[action] = command
                else:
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
        if crv or pose_method:
            planning_ms = (perf_counter() - selection_start) * 1000
        if crv:
            attempted_commands.append(episode.pool[action])
        if grid or native or pose_method:
            # Commit the selection before acquiring the chosen image or depth.
            with (folder / "decisions.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(dict(decision, attempt=index + 1, view_id=action), allow_nan=False) + "\n")
        row = episode.step(action, dvqf_phase=decision["selection_phase"] if native else None)
        if crv or pose_method:
            row["planning_ms"] = planning_ms
        if grid or native or pose_method:
            row.update(selection_phase=decision["selection_phase"], predicted_gain=decision.get("predicted_gain"))
            if native or method == "cvg25_dvqf":
                row["dvqf_score"] = decision.get("dvqf_score")
        save_image(images / f"view_{action:03d}.png", episode.last_image)
        if rgbd:
            np.save(images / f"depth_{action:03d}.npy", source.last_depth, allow_pickle=False)
        if getattr(args, "progress_json", False):
            print("FRAME " + json.dumps(dict(row, budget=budget, q=episode.acquired_views[-1].q.tolist())), flush=True)
        else:
            print(f"Acquisition {row['attempt']}/{budget}, view {action}, {row['corners']} corners", flush=True)

    # Evaluation starts only after the final action, so even live evaluation poses
    # cannot affect the controller or its sequential observation stream.
    tested, failed_test = [], []
    for candidate in episode.test:
        image, view = source.capture(candidate)
        try:
            tested.append(measure(view, image))
        except ValueError as exc:
            failed_test.append({"id": view.id, "reason": str(exc)})
    previous_rmse = None
    for row, estimate in zip(episode.attempts, episode.estimates):
        row.update(heldout_rmse_px=None, translation_mm=None, rotation_deg=None)
        if estimate is not None:
            X, Y = estimate
            error_mm, error_deg = pose_error(X, source.truth)
            row.update(heldout_rmse_px=reprojection_rmse(tested, X, Y) if Y is not None else None,
                       translation_mm=error_mm, rotation_deg=error_deg)
        if grid:
            current_rmse = row["heldout_rmse_px"]
            row["heldout_reduction_px"] = (previous_rmse - current_rmse
                                           if previous_rmse is not None and current_rmse is not None else None)
            previous_rmse = current_rmse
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
    summary = dict(model_id=MODEL_ID, urdf_sha256=URDF_SHA256, base_frame="Link_Base",
                   appearance=source.appearance, appearance_urdf_sha256=source.appearance_sha256,
                   gripper_frame="TCP_Link_L", camera_frame="WristCamera (OpenCV optical)",
                   backend=source.label, method=method, policy=policy_name, solver=solver, budget=budget, seed=args.seed,
                   scene_seed=args.scene_seed if source.backend != "replay" else None, successes=len(data),
                   heldout_ids=[v.id for v in episode.test], heldout_successes=len(tested), heldout_failures=failed_test,
                   translation_mm=last["translation_mm"], rotation_deg=last["rotation_deg"],
                   heldout_rmse_px=last["heldout_rmse_px"], K=K.tolist(),
                   T_gripper_camera=None if episode.X is None else episode.X.tolist(),
                   T_base_board=None if episode.Y is None else episode.Y.tolist())
    if crv:
        summary["pool_setup_ms"] = pool_setup_ms
    if pose_method:
        summary.update(observation_model="ChArUco multi-corner PnP", candidate_geometry="multi-orientation arm poses",
                       candidate_count=len(episode.pool) + len(episode.acquired_views))
    if board_variant:
        summary.update(candidate_count=len(BOARD_POOL_IDS), scene_seed=source.seed,
                       quality_scoring=board_policy in QUALITY_METHODS, board_quality_model_sha256=model_digest,
                       annealing=board_policy in ANNEAL_METHODS,
                       annealing_steps=ANNEAL_STEPS if board_policy in ANNEAL_METHODS else 0,
                       full_board=False)
    if native or method == "cvg25_dvqf":
        summary.update(dvqf_upstream="Dec-twinkle/handeye_sim@32d081ca4bbdbd1fd9e0938bda8e6255778a9b96",
                       dvqf_protocol="board-frame mean wrist command" if native else "same TCP grid, CVG25 solver",
                       dvqf_frontend="ChArUco RGB-D" if native else "ChArUco RGB-D centre and history PnP")
    if solver == "cvg25":
        summary.update(reference_point_base=source.base_reference.tolist(), reference_corner_id=BOARD_CENTER_ID,
                       depth_type="distance_to_image_plane", depth_unit="m",
                       depth_scale_optimizer="Nelder-Mead", depth_scale_initial=1.0,
                       depth_scale=episode.depth_scale, registration_rmse_m=episode.registration_rmse_m)
    write_json(folder / "summary.json", summary)
    if (episode.X is None or not tested) and not getattr(args, "comparison", False):
        raise RuntimeError(f"Insufficient usable frames to evaluate; diagnostics saved to {folder}")
    print("RESULT " + str(folder.resolve()), flush=True)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, help="Independent acquisition and calibration method")
    parser.add_argument("--policy", choices=NBV_METHODS, help="Legacy view selection option")
    parser.add_argument("--solver", choices=("park", "cvg25"), help="Legacy solver option")
    parser.add_argument("--backend", choices=("auto", "pinhole", "replay", "isaac-live"), default="auto")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--budget", type=int, help="Acquisition attempts (48 for CRV and RGB-D methods, 12 for legacy NBV)")
    parser.add_argument("--progress-json", action="store_true", help="Emit per-frame results for the desktop panel")
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--scene-seed", type=int, default=2023)
    args = parser.parse_args()
    try:
        _, _, solver = resolve_method(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.backend == "isaac-live":
        from .isaac_scene import IsaacCamera
        with IsaacCamera(headless=True, depth=solver in ("cvg25", "dvqf")) as camera:
            run(args, camera)
    else:
        run(args)


if __name__ == "__main__":
    main()
