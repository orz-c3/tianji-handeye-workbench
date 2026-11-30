"""Compare up to four hand-eye methods with shared holdouts and a common budget."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import sleep
import traceback
from uuid import uuid4

from .capture_cvg25_pairs import COMPARISON_DESTINATION, DESTINATION, SEEDS
from .cvg25_nbv import DEPTH_SIGMA_M, PIXEL_SIGMA_PX
from .experiment import (ARM_METHODS, BOARD_POOL_IDS, BOARD_POSE_METHOD, BOARD_POSE_VARIANTS,
                         DEFAULT_GRID_METHODS, DEFAULT_RESULTS, DEPTH_PLANE_METHOD, GRID_METHODS, METHODS, RGBD_METHODS, ROOT,
                         VALIDATION_DEPTH_FRAMES, run)
from .robot_versions import add_robot_argument, get_robot_version
from .method_labels import CRV_LABELS, DEPTH_PLANE_LABEL
from .quality_history import add_library_arguments, prepare_history, save_history, validate_library_options
from .vision import cv2
from experiments.board_factorial.policy import ONLINE_METHOD


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def progress(message):
    print("PAIR_PROGRESS " + json.dumps({"message": message}, ensure_ascii=False), flush=True)


def save_config(path, config):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    # Windows permits readers to briefly hold the old snapshot without delete sharing.
    for attempt in range(8):
        try:
            tmp.replace(path)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 7:
                raise
            sleep(min(.02 * 2**attempt, .5))


def snapshot_model(trial, filename, default_model, key, original_trial):
    """Copy the coefficients used for selection and verify any original capture fingerprint."""
    source = default_model
    recorded = None
    if original_trial is not None and (original_trial / "run_config.json").is_file():
        original = json.loads((original_trial / "run_config.json").read_text(encoding="utf-8-sig"))
        recorded = original.get(key)
        if recorded:
            source = original_trial / recorded["file"]
    data = source.read_bytes()
    fingerprint = sha256(data).hexdigest()
    if recorded and fingerprint != recorded["sha256"]:
        raise ValueError(f"已保存的质量模型与采图时的指纹不一致：{source}")
    (trial / filename).write_bytes(data)
    return dict(file=filename, sha256=fingerprint)


LABELS = {"cvg25_grid": "CVG25 固定网格", "cvg25_nbv": "NBV + CVG25", "information": "信息增益（NBV）",
          DEPTH_PLANE_METHOD: DEPTH_PLANE_LABEL,
          **CRV_LABELS, "diversity": "位姿多样性", "random": "随机选点", "custom": "我的选点策略",
          "dvqf": "DVQF 板系多朝向", "cvg25_dvqf": "DVQF 评分 + CVG25"}


def saved_dataset_id(root):
    """Select one saved observation set; a historical trial keeps its recorded order."""
    if (root / "manifest.json").is_file():
        return json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))["seed"]
    bank = root / "captures" if (root / "captures").is_dir() else root
    saved = {int(p.parent.name[5:]) for p in bank.glob("seed_*/manifest.json") if p.parent.name[5:].isdecimal()}
    if not saved:
        raise FileNotFoundError(f"找不到已保存的观测，请选择含有 manifest.json 的图库：{root}")
    config_path = bank.parent / "run_config.json"
    if config_path.is_file():
        for key in json.loads(config_path.read_text(encoding="utf-8-sig")).get("seeds", []):
            if key in saved:
                return key
    return min(saved)


def capture_fresh(isaac, seeds, capture_root, trial, methods, budget, selected_only, model_env=None,
                  *, validation_budget=6, validation_depth_frames=VALIDATION_DEPTH_FRAMES,
                  quality_alarm=False, robot_version=None):
    prefix = {str(seed): (f"第 {index}/{len(seeds)} 组 · " if len(seeds) > 1 else "")
              for index, seed in enumerate(seeds, start=1)}
    if selected_only:
        command = [str(isaac / "python.bat"), "-m", "handeye.capture_selected", "--trial", str(trial),
                   "--methods", *methods, "--budget", str(budget), "--seeds", *map(str, seeds)]
    else:
        command = [str(isaac / "python.bat"), "-m", "handeye.capture_cvg25_pairs",
                   "--output", str(capture_root), "--rgb-validation", "--seeds", *map(str, seeds)]
    command.extend(["--robot-version", get_robot_version(robot_version).version,
                    "--validation-budget", str(validation_budget), "--validation-depth-frames", str(validation_depth_frames)])
    if quality_alarm:
        command.append("--quality-alarm")
    with (trial / "isaac.log").open("w", encoding="utf-8") as log:
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
        env.update(model_env or {})
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              env=env,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                              text=True, encoding="utf-8", errors="replace") as child:
            for line in child.stdout:
                log.write(line)
                if line.startswith("CAPTURE "):
                    _, seed, frames = line.strip().split()
                    progress(f"{prefix[seed]}Isaac 新采图 · {frames} 帧")
                elif line.startswith("ROUND READY "):
                    progress(f"{prefix[line.split()[2]]}候选图库和 {validation_budget} 张独立验证照片已保存")
                elif line.startswith("LIVE_METHOD "):
                    _, seed, method = line.split()
                    progress(f"{prefix[seed]}{LABELS[method]} · 标定 {budget} 拍 · 共享验证 {validation_budget} 拍")
                elif line.startswith("LIVE_FRAME "):
                    _, seed, view = line.split()
                    progress(f"{prefix[seed]}已拍摄视点 {view}")
                elif line.startswith("QUALITY_ALARM "):
                    print(line.rstrip(), flush=True)
            code = child.wait()
        if code:
            raise RuntimeError(f"Isaac 采集退出码为 {code}，详细记录见 {log.name}")


def round_dataset(root, seed, methods, budget, robot_version=None, *, validation_budget=6):
    """Resolve a selected bank, a result's capture folder, or a single seed directory."""
    directory = next((p for p in (root, root/f"seed_{seed}", root/"captures"/f"seed_{seed}")
                      if (p/"manifest.json").is_file()), None)
    if directory is None:
        raise FileNotFoundError(f"找不到该组观测，请选择已保存的图库或重新采图：{root}")
    data = json.loads((directory/"manifest.json").read_text(encoding="utf-8-sig"))
    model = get_robot_version(robot_version)
    if not model.matches(data):
        raise ValueError(f"所选图库与 {model.version} 机械臂的型号或 URDF 指纹不匹配：{directory}")
    if data.get("seed") != seed:
        raise ValueError("所选图库的观测标识与请求的数据集不匹配。")
    ids = [v["id"] for v in data["views"]]
    holdout_ids = data.get("holdout_ids", ())
    held = set(holdout_ids)
    if len(ids) != len(set(ids)) or len(held) != len(holdout_ids) or {i for i in ids if i < 1000} != held:
        raise ValueError(f"图库视点编号或独立验证集不完整：{directory}")
    if len(held) < validation_budget:
        raise ValueError(f"图库只有 {len(held)} 个独立验证视点，本轮需要 {validation_budget} 个。"
                         "请重新采图、选择其他图库或调低验证预算。")
    validation_rows = [v for v in data["views"] if v["id"] in held]
    if any(not v.get("image") or not (directory / v["image"]).is_file() for v in validation_rows):
        raise ValueError(f"图库缺少已登记的验证照片：{directory}")
    validation_images = {v["image"] for v in validation_rows}
    validation_commands = {tuple(v["q"]) for v in validation_rows}
    if (len(validation_images) != len(held) or len(validation_commands) != len(held)
            or any(v.get("image") in validation_images or tuple(v["q"]) in validation_commands
                   for v in data["views"] if v["id"] not in held)):
        raise ValueError(f"验证照片和姿态必须相互独立，并与标定视点分开：{directory}")
    if any(m in RGBD_METHODS for m in methods) and {i for i in ids if 1000<=i<2000} != set(range(1000,1048)):
        raise ValueError("所选图库缺少完整的 CVG25 网格位置。")
    if "dvqf" in methods:
        native_views = [v for v in data["views"] if v.get("role") == "dvqf" and "image" in v]
        if len(native_views) < budget:
            raise ValueError("所选图库缺少 DVQF 在线生成的多朝向观测。请指定对应的 DVQF 采集目录或使用实时采图。")
    if set(methods).intersection(set(ARM_METHODS) - set(BOARD_POSE_VARIANTS)) and (
            data.get("acquisition") != "method_comparison" or sum(2000 <= i < 3000 for i in ids) < budget):
        raise ValueError("所选图库缺少常规机械臂视点；请使用自动匹配图库，或用所选方法重新采图。")
    if BOARD_POSE_METHOD in methods and {i for i in ids if 2000 <= i < 3000} != set(range(2000, 2048)):
        raise ValueError("CRV 基础方法回放需要完整的 48 个多朝向候选指令。")
    if DEPTH_PLANE_METHOD in methods:
        if (data.get("depth_type") != "distance_to_image_plane" or data.get("depth_unit") != "m"
                or any(data.get(key) is False for key in ("rgb_depth_registered", "depth_synchronized"))):
            raise ValueError("固定板平面标定需要已配准、同步的米制轴向深度。")
        arm = {v["id"]: v for v in data["views"] if 2000 <= v["id"] < 2048}
        if len(arm) != 48:
            raise ValueError("固定板平面标定需要完整的 48 个多朝向候选指令。")
        planned = data.get("selected_by_method", {}).get(DEPTH_PLANE_METHOD, [])[:budget]
        if len(planned) == budget and set(planned).issubset(arm):
            required = [arm[i] for i in planned]
        else:
            required = list(arm.values())
        for v in required:
            depth_files = v.get("depth_frames", [v["depth"]] if v.get("depth") else [])
            if (not v.get("image") or not (directory / v["image"]).is_file()
                    or not depth_files or not (directory / depth_files[0]).is_file()):
                raise ValueError(f"所选图库缺少深度标定所需的多朝向 RGB-D 观测（视点 {v['id']}）。")
    board_variants = set(methods).intersection(BOARD_POSE_VARIANTS)
    if board_variants:
        catalog = {v["id"] for v in data["views"] if v.get("role") == "board_variant"}
        if catalog != set(BOARD_POOL_IDS):
            raise ValueError("所选方法需要含完整 192 个多朝向候选指令的新版图库。")
        if data.get("partial_bank"):
            if not board_variants.issubset(data.get("methods", ())) or data.get("budget", 0) < budget:
                raise ValueError("所选图库缺少对应 CRV 变体或指定预算的采图记录。")
            images = {v["id"] for v in data["views"] if "image" in v}
            for method in board_variants:
                selected = data.get("selected_by_method", {}).get(method, [])[:budget]
                if len(selected) != budget or not images.issuperset(selected) or not images.issuperset(held):
                    raise ValueError(f"所选图库缺少 {LABELS[method]} 在该预算内的图像或独立测试图。")
    return directory


def observation_bank(output, methods, budget, seeds, robot_version=None, *, validation_budget=6):
    """Find a completed live experiment that recorded the requested observation-driven run."""
    roots = {output.resolve(), (DEFAULT_RESULTS / "paired").resolve()}
    model = get_robot_version(robot_version)
    configs = sorted((p for root in roots for p in root.glob("*/run_config.json")),
                     key=lambda p: p.parent.name, reverse=True)
    for path in configs:
        config = json.loads(path.read_text(encoding="utf-8-sig"))
        recorded_budget = config.get("budget", 0)
        # Shorter fixed-grid schedules use different initialization commands.
        # A full 48-view grid has all frames for any shorter grid schedule.
        # Built-in arm policies also choose each successive view independently
        # of the remaining budget. A user-defined policy can inspect that budget.
        prefix_methods = {*ARM_METHODS, "dvqf"} - {"custom"}
        if recorded_budget == 48:
            prefix_methods.update(GRID_METHODS)
        short_replay = set(methods) <= prefix_methods
        if (model.matches(config) and config.get("status") == "completed" and config.get("backend") == "isaac-live"
                and set(methods).issubset(config["methods"])
                and (recorded_budget == budget or (recorded_budget > budget and short_replay))
                and set(seeds or ()).issubset(config["seeds"]) and (path.parent / "captures").is_dir()):
            candidate = path.parent / "captures"
            try:
                for seed in seeds or [saved_dataset_id(candidate)]:
                    round_dataset(candidate, seed, methods, budget, model, validation_budget=validation_budget)
            except (ValueError, FileNotFoundError):
                continue
            return candidate
    raise FileNotFoundError(f"未找到与 {model.version} 机械臂、所选方法、{budget} 拍标定和 {validation_budget} 拍"
                            "独立验证匹配的图库。请实时采图或指定已有图库。")


def experiment(args):
    model = get_robot_version(getattr(args, "robot_version", None))
    methods = list(args.methods)
    if not 1 <= len(methods) <= 4 or len(set(methods)) != len(methods) or not set(methods) <= set(METHODS):
        raise ValueError("请选择一至四个不同的方法")
    validate_library_options(args, ONLINE_METHOD in methods, args.backend == "replay")
    budget = args.budget
    validation_budget = getattr(args, "validation_budget", 6)
    depth_frames = getattr(args, "validation_depth_frames", VALIDATION_DEPTH_FRAMES)
    if not isinstance(depth_frames, int) or depth_frames < 1:
        raise ValueError("每个验证视点的深度帧数须为正整数。")
    quality_alarm = getattr(args, "quality_alarm", False)
    if not 1 <= budget <= 48:
        raise ValueError("每种方法的采图预算须为 1 到 48")
    if not 1 <= validation_budget <= 48:
        raise ValueError("验证预算须为 1 到 48 拍")
    include_arm = any(m in ARM_METHODS for m in methods)
    isaac = Path(os.environ.get("ISAAC_SIM_PATH", "D:/Isaac/Sim")).resolve()
    if args.backend == "isaac-live" and not (isaac / "python.bat").is_file():
        raise FileNotFoundError(f"找不到 Isaac Sim 的 python.bat，请检查 ISAAC_SIM_PATH：{isaac}")
    if args.captures and args.backend != "replay":
        raise ValueError("指定已有采图目录时请选择回放模式")
    replay_root = None
    if args.backend == "replay":
        if args.captures:
            replay_root = args.captures.resolve()
        else:
            bank = model.dataset_path(COMPARISON_DESTINATION if include_arm else DESTINATION)
            requested_seeds = getattr(args, "seeds", None)
            if bank.is_dir() and not set(methods).intersection((*BOARD_POSE_VARIANTS, "dvqf")):
                try:
                    for seed in requested_seeds or [saved_dataset_id(bank)]:
                        round_dataset(bank, seed, methods, budget, model, validation_budget=validation_budget)
                    replay_root = bank.resolve()
                except (FileNotFoundError, ValueError):
                    pass
            if replay_root is None:
                replay_root = observation_bank(args.output, methods, budget, requested_seeds, model,
                                               validation_budget=validation_budget)
    if getattr(args, "seeds", None) is None:
        seeds = (saved_dataset_id(replay_root) if replay_root is not None else SEEDS[0],)
    else:
        seeds = tuple(args.seeds)
        if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
            raise ValueError("历史轮次标识须为互不重复的非负整数")
    key = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    trial = args.output.resolve() / key
    try:
        trial.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        # Two workbenches can start a trial within the same Windows clock tick.
        trial = trial.with_name(f"{key}_{uuid4().hex}")
        trial.mkdir(parents=True, exist_ok=False)
    print(f"PAIR_DIR {trial}", flush=True)
    capture_root = trial / "captures" if args.backend == "isaac-live" else replay_root
    config_path = trial / "run_config.json"
    config = dict(schema_version=3, status="running", started_at=timestamp(), backend=args.backend,
                  capture_root=str(capture_root) if capture_root else None, seeds=seeds, methods=methods,
                  budget=budget, validation_budget=validation_budget, total_budget=budget + validation_budget,
                  heldout_per_seed=validation_budget, validation_depth_frames=depth_frames, quality_alarm=quality_alarm,
                  **model.metadata(),
                  sigma_pixel_px=PIXEL_SIGMA_PX, sigma_axial_depth_m=DEPTH_SIGMA_M,
                  solvers={m:("AX=XB + nonlinear refinement" if m == "dvqf" else
                              "Fixed-board depth planes + joint metric scale" if m == DEPTH_PLANE_METHOD else
                              "Park-Martin + joint corner reprojection" if m in (BOARD_POSE_METHOD, *BOARD_POSE_VARIANTS) else
                              "CVG25 Nelder-Mead + SVD" if m in RGBD_METHODS else "Park-Martin") for m in methods},
                  depth_scale_initial=1.0,
                  python=platform.python_version(), opencv=cv2.__version__, run_folders={},
                  source_sha256={}, manifests_sha256={})
    save_config(config_path, config)
    try:
        from .paired_report import generate_report
        import matplotlib.pyplot  # Check the desktop plotting runtime before starting Isaac.
        config["packages"] = {name:version(name) for name in ("numpy","scipy","matplotlib","Pillow")}
        method_sources = ["dvqf"] if {"dvqf", "cvg25_dvqf"}.intersection(methods) else []
        if DEPTH_PLANE_METHOD in methods:
            method_sources.append("depth_plane")
        if quality_alarm:
            from .quality_alarm_log import RunAlarms
            method_sources.extend(("quality_alarm", "quality_alarm_log"))
            relative = "experiments/marker_image_quality/model.py"
            config["source_sha256"][relative] = sha256((ROOT / relative).read_bytes()).hexdigest()
        board_variants = set(methods).intersection(BOARD_POSE_VARIANTS)
        if BOARD_POSE_METHOD in methods or board_variants:
            method_sources.append("crv_board_pose")
        model_env = {}
        if board_variants:
            from experiments.board_factorial.policy import ANNEAL_STEPS
            config["board_pose_variants"] = dict(initial_candidates=len(BOARD_POOL_IDS), full_board=False,
                                                  annealing_steps_per_search=ANNEAL_STEPS)
            for module in ("policy", "pool", "quality"):
                relative = f"experiments/board_factorial/{module}.py"
                config["source_sha256"][relative] = sha256((ROOT / relative).read_bytes()).hexdigest()
        if {"crv_board_pose_quality", "crv_board_pose_quality_anneal"}.intersection(board_variants):
            from experiments.board_factorial.quality import MODEL
            filename = "board_quality_model.json"
            original_trial = round_dataset(replay_root, seeds[0], methods, budget, model,
                                           validation_budget=validation_budget).parent.parent if replay_root else None
            config["board_quality_model"] = snapshot_model(trial, filename, MODEL, "board_quality_model", original_trial)
            model_env["HAND_EYE_BOARD_QUALITY_MODEL"] = str(trial / filename)
        history = None
        if ONLINE_METHOD in methods:
            from experiments.board_factorial.online_quality import OnlineQuality, load_rule
            if replay_root is not None:
                dataset = round_dataset(replay_root, seeds[0], methods, budget, model, validation_budget=validation_budget)
                manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8-sig"))
                if "online_quality_rule" not in manifest:
                    raise ValueError("所选图库缺少在线质量评估启用规则。")
                rule = manifest["online_quality_rule"]
            else:
                path = getattr(args, "online_rule", None) or model.online_quality_rule_path
                rule = load_rule(path)
                library, history = prepare_history(args, args.backend, model)
                config["quality_library"] = str(library)
                config["online_quality_history"] = save_history(trial, history)
                print(f"QUALITY_LIBRARY {library}", flush=True)
            method_sources.extend(("quality_library", "quality_history"))
            config["online_quality_rule"] = OnlineQuality(rule).rule
            relative = "experiments/board_factorial/online_quality.py"
            config["source_sha256"][relative] = sha256((ROOT / relative).read_bytes()).hexdigest()
        if "dvqf" in methods:
            method_sources.append("dvqf_observations")
        if "cvg25_dvqf" in methods:
            method_sources.append("dvqf_grid")
        for name in ("paired_experiment","experiment","cvg25","cvg25_views","cvg25_nbv",*method_sources,"vision","kinematics","capture_selected",
                     "policies","model_geometry","robot_versions","isaac_scene","capture_cvg25_pairs","paired_report"):
            config["source_sha256"][name] = sha256(Path(__file__).with_name(name+".py").read_bytes()).hexdigest()
        selected_live = args.backend == "isaac-live" and (not set(methods) <= set(GRID_METHODS)
                                                         or budget < 48 or len(methods) == 1)
        if args.backend == "isaac-live":
            version_file = isaac / "VERSION"
            if version_file.is_file():
                config["isaac_version"] = version_file.read_text(encoding="utf-8-sig").strip()
        save_config(config_path, config)
        if args.backend == "isaac-live":
            progress("正在启动 Isaac，重新采集实验数据")
            capture_fresh(isaac, seeds, capture_root, trial, methods, budget, selected_live, model_env,
                          validation_budget=validation_budget, validation_depth_frames=depth_frames,
                          quality_alarm=quality_alarm, robot_version=model)
        datasets = {}
        if capture_root is not None:
            for seed in seeds:
                datasets[seed] = round_dataset(capture_root, seed, methods, budget, model,
                                               validation_budget=validation_budget)
                config["manifests_sha256"][str(seed)] = sha256((datasets[seed]/"manifest.json").read_bytes()).hexdigest()
        if "custom" in methods:
            config["source_sha256"]["my_policy"] = sha256((ROOT/"my_policy.py").read_bytes()).hexdigest()
        save_config(config_path, config)
        with (trial/"runs.log").open("w", encoding="utf-8") as log:
            for index, seed in enumerate(seeds, start=1):
                alarms = None
                if quality_alarm and not selected_live:
                    shared_bank = datasets[seed] if args.backend == "isaac-live" else None
                    alarms = RunAlarms(shared_bank)
                for method in config["methods"]:
                    group = f"第 {index}/{len(seeds)} 组 · " if len(seeds) > 1 else ""
                    progress(f"{group}{LABELS[method]} · 标定 {budget} 拍 · 验证 {validation_budget} 拍")
                    output = trial/"runs"/f"seed_{seed}"
                    if selected_live:
                        summaries = [s for s in output.glob(f"*_{method}/summary.json")
                                     if json.loads(s.read_text(encoding="utf-8"))["method"] == method]
                        if len(summaries) != 1:
                            raise RuntimeError(f"第 {index} 轮的 {LABELS[method]} 实时结果缺失或重复")
                        directory = summaries[0].parent
                    else:
                        options = argparse.Namespace(method=method, backend="replay" if capture_root else "pinhole",
                                                     budget=budget, validation_budget=validation_budget,
                                                     validation_depth_frames=depth_frames,
                                                     seed=seed, comparison=True, robot_version=model.version,
                                                     dataset=datasets.get(seed), scene_seed=seed,
                                                     output=output, progress_json=False,
                                                     board_quality_model_path=model_env.get("HAND_EYE_BOARD_QUALITY_MODEL"),
                                                     online_quality_rule=config.get("online_quality_rule"))
                        if method == ONLINE_METHOD and history is not None:
                            options.quality_library = config["quality_library"]
                            options.online_quality_input = history
                        if alarms is not None:
                            directory = alarms.run(options, log=log)
                        else:
                            with redirect_stdout(log):
                                directory = run(options)
                    config["run_folders"].setdefault(str(seed), {})[method] = directory.relative_to(trial).as_posix()
                    save_config(config_path, config)
        progress("正在生成精度曲线和实验报告")
        generate_report(trial)
        config.update(status="completed", finished_at=timestamp())
        save_config(config_path, config)
    except Exception as error:
        config.update(status="failed", error=str(error), finished_at=timestamp())
        save_config(config_path, config)
        (trial/"error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    print(f"PAIR_RESULT {trial}", flush=True)
    return trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_robot_argument(parser)
    add_library_arguments(parser)
    parser.add_argument("--backend", choices=("isaac-live","replay","pinhole"), default="isaac-live")
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=DEFAULT_GRID_METHODS)
    parser.add_argument("--budget", type=int, default=48)
    parser.add_argument("--validation-budget", type=int, default=6,
                        help="Independent validation captures shared by the methods (1–48)")
    parser.add_argument("--validation-depth-frames", type=int, default=VALIDATION_DEPTH_FRAMES,
                        help="Stationary depth frames per training and validation pose for depth_plane (default 5)")
    parser.add_argument("--seeds", nargs="+", type=int, help="Data round IDs for paired comparisons")
    parser.add_argument("--captures", type=Path, help="Saved bank containing seed_N subdirectories (replay)")
    parser.add_argument("--quality-alarm", action="store_true", help="Check each acquired image for operator advisories")
    parser.add_argument("--online-rule", type=Path, help="Candidate p and r thresholds for fresh acquisition")
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS / "paired")
    experiment(parser.parse_args())


if __name__ == "__main__":
    main()
