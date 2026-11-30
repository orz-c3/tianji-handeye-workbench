"""Acquire matched RGB-D banks for fixed-grid and variable-pose calibration methods."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from .cvg25_views import grid_views
from .isaac_scene import IsaacCamera, save_validation_depths
from .kinematics import BASE_LINK, RobotModel, TCP_LINK, T_BASE_BOARD
from .robot_versions import add_robot_argument, get_robot_version
from .vision import BOARD_SIZE_M, cv2


SEEDS = (7, 19, 42, 71, 101, 137, 256, 401, 731, 2023)
ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "benchmarks/tianji/cvg25_nbv48_trial/captures"
COMPARISON_DESTINATION = ROOT / "datasets/tianji_method_comparison"


def capture_round(camera, grid, robot, seed, directory, *, include_arm=False, quality_alarm=False,
                  validation_budget=6, validation_depth_frames=5, rgb_validation=False):
    if not 1 <= validation_budget <= 48:
        raise ValueError("验证预算须为 1 到 48 拍")
    if validation_depth_frames < 1:
        raise ValueError("每个验证视点至少需要一张深度图")
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Completed dataset already exists: {directory}")
    validation_pool_size = max(40, validation_budget)
    test_ids = np.random.default_rng(seed).permutation(validation_pool_size)[:validation_budget].tolist()
    test_poses = robot.candidates(count=validation_pool_size, seed=seed)
    schedule = [(view.id, view.q, "grid") for view in sorted(grid, key=lambda view: view.id)]
    if include_arm:
        arm_poses = robot.candidates(count=48, seed=np.random.SeedSequence([seed, 8317]))
        schedule.extend((2000 + i, q, "arm") for i, q in enumerate(arm_poses))
    schedule.extend((test_id, test_poses[test_id], "holdout") for test_id in test_ids)
    start = datetime.now(timezone.utc).isoformat()
    views = []
    if quality_alarm:
        from .quality_alarm_log import bank_frame
    for index, (view_id, q, role) in enumerate(schedule, start=1):
        if role == "holdout" and rgb_validation:
            rgb, gripper = camera.acquire(q, with_depth=False)
        elif role == "holdout":
            rgb, gripper = camera.acquire_validation_depth(q, validation_depth_frames)
        else:
            rgb, gripper = camera.acquire(q)
        image_path = directory / f"view_{view_id:03d}.png"
        depth_path = directory / f"depth_{view_id:03d}.npy"
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".png", bgr)
        if not ok:
            raise OSError(f"Failed to encode RGB frame for view {view_id}")
        encoded.tofile(image_path)
        entry = dict(id=view_id, role=role, image=image_path.name, q=q.tolist(),
                     T_base_gripper=gripper.tolist())
        if role == "holdout" and not rgb_validation:
            entry.update(depth=depth_path.name, **save_validation_depths(directory, depth_path.name, camera,
                                                                          validation_depth_frames))
        elif camera.last_depth is not None:
            np.save(depth_path, camera.last_depth, allow_pickle=False)
            entry["depth"] = depth_path.name
        views.append(entry)
        if quality_alarm and role != "holdout":
            bank_frame(seed, index, view_id, rgb, image_path)
        if index % 12 == 0:
            print(f"CAPTURE {seed} {index}/{len(schedule)}", flush=True)
    x, board = camera.truth()
    (directory / "truth.json").write_text(json.dumps(
        dict(T_gripper_camera=x.tolist(), T_base_board=board.tolist()), indent=2), encoding="utf-8")
    reference = T_BASE_BOARD @ [BOARD_SIZE_M[0]/2, BOARD_SIZE_M[1]/2, 0., 1.]
    acquisition = "method_comparison" if include_arm else "cvg25_grid"
    model = camera.model
    manifest = dict(source="isaac-rtx", acquisition=acquisition, **model.metadata(),
                    base_frame=BASE_LINK, gripper_frame=TCP_LINK,
                    appearance=model.appearance_path.name, appearance_urdf_sha256=model.appearance_sha256,
                    camera=str(camera.camera.GetPath()), depth_type="distance_to_image_plane",
                    depth_unit="m", rgb_depth_registered=True, depth_synchronized=True,
                    reference_point_base=reference[:3].tolist(),
                    seed=seed, started_utc=start, finished_utc=datetime.now(timezone.utc).isoformat(),
                    capture_protocol="training_id_order_then_holdout",
                    capture_order=[v["id"] for v in views], validation_budget=validation_budget,
                    validation_depth_frames=0 if rgb_validation else validation_depth_frames, holdout_ids=test_ids,
                    views=sorted(views, key=lambda v: v["id"]))
    pending = directory / "manifest.pending"
    pending.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pending.replace(manifest_path)
    print(f"ROUND READY {seed} {manifest_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_robot_argument(parser)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS[:1], help=argparse.SUPPRESS)
    parser.add_argument("--validation-budget", type=int, default=6)
    parser.add_argument("--validation-depth-frames", type=int, default=5)
    parser.add_argument("--rgb-validation", action="store_true", help="Only capture RGB at the held-out poses")
    parser.add_argument("--include-arm", action="store_true",
                        help="Add 48 variable-orientation candidates per seed for Park–Martin methods")
    parser.add_argument("--quality-alarm", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use unique, non-negative seeds")
    if not 1 <= args.validation_budget <= 48:
        parser.error("Validation budget must be between 1 and 48")
    if args.validation_depth_frames < 1:
        parser.error("Each validation view requires at least one depth frame")
    model = get_robot_version(args.robot_version)
    output = args.output or model.dataset_path(COMPARISON_DESTINATION if args.include_arm else DESTINATION)
    robot = RobotModel(robot_version=model)
    grid = grid_views(robot)
    with IsaacCamera(headless=True, depth=True, robot_version=model) as camera:
        for seed in args.seeds:
            directory = output.resolve() / f"seed_{seed}"
            manifest = directory / "manifest.json"
            if manifest.is_file():
                recorded = json.loads(manifest.read_text(encoding="utf-8-sig"))
                if not model.matches(recorded):
                    raise FileExistsError(f"已有观测与所选的 {model.version} 型号不匹配：{directory}")
                if args.include_arm and recorded.get("acquisition") != "method_comparison":
                    raise FileExistsError(f"Existing round has no arm-pose bank: {directory}")
                if len(set(recorded.get("holdout_ids", []))) < args.validation_budget:
                    raise FileExistsError(f"已有图库的独立验证拍数不足 {args.validation_budget}；请指定新的输出目录。")
                requested = set(recorded["holdout_ids"][:args.validation_budget])
                by_id = {v["id"]: v for v in recorded["views"]}
                for view_id in requested:
                    row = by_id[view_id]
                    if not row.get("image") or not (directory / row["image"]).is_file():
                        raise FileExistsError(f"视点 {view_id} 缺少留出 RGB 照片；请指定新的输出目录。")
                    if args.rgb_validation:
                        continue
                    files = row.get("depth_frames", [row["depth"]] if row.get("depth") else [])
                    if (len(files) < args.validation_depth_frames or len(set(files)) != len(files)
                            or not all((directory / name).is_file() for name in files[:args.validation_depth_frames])):
                        raise FileExistsError(f"视点 {view_id} 的深度帧不足 {args.validation_depth_frames}；请指定新的输出目录。")
                print(f"Previously completed round {seed}", flush=True)
                continue
            capture_round(camera, grid, robot, seed, directory, include_arm=args.include_arm,
                          quality_alarm=args.quality_alarm, validation_budget=args.validation_budget,
                          validation_depth_frames=args.validation_depth_frames, rgb_validation=args.rgb_validation)


if __name__ == "__main__":
    main()
