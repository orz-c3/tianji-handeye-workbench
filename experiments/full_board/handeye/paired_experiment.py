"""Compare up to four hand-eye methods with shared holdouts and a common budget."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
from importlib.util import find_spec
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback

from .capture_cvg25_pairs import COMPARISON_DESTINATION, DESTINATION, SEEDS
from .cvg25_nbv import DEPTH_SIGMA_M, PIXEL_SIGMA_PX
from .experiment import CRV_METHODS, DEFAULT_GRID_METHODS, DEFAULT_RESULTS, GRID_METHODS, METHODS, NBV_METHODS, RGBD_METHODS, ROOT, run
from .kinematics import MODEL_ID, URDF_SHA256
from .vision import cv2


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def progress(message):
    print("PAIR_PROGRESS " + json.dumps({"message": message}, ensure_ascii=False), flush=True)


def save_config(path, config):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


LABELS = {"cvg25_grid": "CVG25 固定网格", "cvg25_nbv": "NBV + CVG25", "information": "信息增益（NBV）",
          "crv2023_quality": "CRV 2023 + 质量评分", "crv2023_anneal": "CRV 2023 + 退火",
          "crv2023_quality_anneal": "CRV 2023 + 质量评分与退火",
          "crv2023": "CRV 2023", "diversity": "位姿多样性", "random": "随机选点", "custom": "我的选点策略",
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


def capture_fresh(isaac, seeds, capture_root, trial, methods, budget, selected_only, quality_model=None,
                  full_board=False, reference_captures=None):
    prefix = {str(seed): (f"第 {index}/{len(seeds)} 组 · " if len(seeds) > 1 else "")
              for index, seed in enumerate(seeds, start=1)}
    if selected_only:
        command = [str(isaac / "python.bat"), "-m", __package__ + ".capture_selected", "--trial", str(trial),
                   "--methods", *methods, "--budget", str(budget), "--seeds", *map(str, seeds)]
        if full_board:
            command.append("--full-board")
        if reference_captures:
            command.extend(["--reference-captures", str(reference_captures)])
    else:
        command = [str(isaac / "python.bat"), "-m", "handeye.capture_cvg25_pairs",
                   "--output", str(capture_root), "--seeds", *map(str, seeds)]
    with (trial / "isaac.log").open("w", encoding="utf-8") as log:
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
        if quality_model is not None:
            env["HAND_EYE_QUALITY_MODEL"] = str(quality_model)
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
                    progress(f"{prefix[line.split()[2]]}候选图库和 6 个独立测试视点已保存")
                elif line.startswith("LIVE_METHOD "):
                    _, seed, method = line.split()
                    progress(f"{prefix[seed]}{LABELS[method]} · 实时采图 · 每种方法预算 {budget}")
                elif line.startswith("LIVE_FRAME "):
                    _, seed, view = line.split()
                    progress(f"{prefix[seed]}已拍摄视点 {view}")
            code = child.wait()
        if code:
            raise RuntimeError(f"Isaac 采集退出码为 {code}，详细记录见 {log.name}")


def round_dataset(root, seed, methods, budget, full_board=False):
    """Resolve a selected bank, a result's capture folder, or a single seed directory."""
    directory = next((p for p in (root, root/f"seed_{seed}", root/"captures"/f"seed_{seed}")
                      if (p/"manifest.json").is_file()), None)
    if directory is None:
        raise FileNotFoundError(f"找不到该组观测，请选择已保存的图库或重新采图：{root}")
    data = json.loads((directory/"manifest.json").read_text(encoding="utf-8-sig"))
    if data.get("seed") != seed:
        raise ValueError("所选图库的观测标识与请求的数据集不匹配。")
    if set(methods).intersection(CRV_METHODS) and data.get("full_board", False) != full_board:
        raise ValueError("回放的整板入镜约束须与原实验一致，请核对所选图库和 --full-board 设置。")
    ids = [v["id"] for v in data["views"]]
    held = set(data.get("holdout_ids", ()))
    if len(ids) != len(set(ids)) or len(held) != 6 or {i for i in ids if i < 1000} != held:
        raise ValueError(f"图库视点编号或独立测试集不完整：{directory}")
    if any(m in RGBD_METHODS for m in methods) and {i for i in ids if 1000<=i<2000} != set(range(1000,1048)):
        raise ValueError("所选图库缺少完整的 CVG25 网格位置。")
    if "crv2023" in methods and budget > 3 and not (
            any(v.get("role") == "observation" for v in data["views"])
            or ("crv2023" in data.get("methods", ()) and data.get("budget", 0) >= budget)):
        raise ValueError("CRV 2023 回放需要含该方法实际采图记录的图库，请选取对应实验或重新采图。")
    variants = set(methods).intersection(CRV_METHODS) - {"crv2023"}
    if variants and budget > 3 and (
            not variants.issubset(data.get("methods", ())) or data.get("budget", 0) < budget):
        raise ValueError("该图库缺少所选 CRV 2023 变体在指定预算内的采图记录。")
    if "dvqf" in methods:
        native_views = [v for v in data["views"] if v.get("role") == "dvqf" and "image" in v]
        if len(native_views) < budget:
            raise ValueError("所选图库缺少 DVQF 在线生成的多朝向观测。请指定对应的 DVQF 采集目录或使用实时采图。")
    if any(m in NBV_METHODS for m in methods) and (
            data.get("acquisition") != "method_comparison" or sum(2000 <= i < 3000 for i in ids) < budget):
        raise ValueError("所选图库缺少常规机械臂视点；请使用自动匹配图库，或用所选方法重新采图。")
    return directory


def observation_bank(output, methods, budget, seeds, full_board=False):
    """Find a completed live experiment that recorded the requested observation-driven run."""
    roots = {output.resolve(), (DEFAULT_RESULTS / "full_board").resolve()}
    configs = sorted((p for root in roots for p in root.glob("*/run_config.json")),
                     key=lambda p: p.parent.name, reverse=True)
    for path in configs:
        config = json.loads(path.read_text(encoding="utf-8-sig"))
        recorded_budget = config.get("budget", 0)
        # Shorter fixed-grid schedules use different initialization commands.
        # A full 48-view grid has all frames for any shorter grid schedule.
        prefix_methods = {*CRV_METHODS, "dvqf"}
        if recorded_budget == 48:
            prefix_methods.update(GRID_METHODS)
        short_replay = set(methods) <= prefix_methods
        if (config.get("status") == "completed" and config.get("backend") == "isaac-live"
                and config.get("full_board", False) == full_board
                and set(methods).issubset(config["methods"])
                and (recorded_budget == budget or (recorded_budget > budget and short_replay))
                and set(seeds or ()).issubset(config["seeds"]) and (path.parent / "captures").is_dir()):
            return path.parent / "captures"
    raise FileNotFoundError("未找到与所选动态视点方法匹配的实时实验。请重新采图或指定已有实验图库。")


def experiment(args):
    methods = list(args.methods)
    if not 1 <= len(methods) <= 4 or len(set(methods)) != len(methods) or not set(methods) <= set(METHODS):
        raise ValueError("请选择一至四个不同的方法")
    budget = args.budget
    if not 1 <= budget <= 48:
        raise ValueError("每种方法的采图预算须为 1 到 48")
    include_arm = any(m in NBV_METHODS for m in methods)
    full_board = getattr(args, "full_board", False)
    reference_captures = getattr(args, "reference_captures", None)
    if full_board and not set(methods).issubset(CRV_METHODS):
        raise ValueError("整板入镜约束适用于 CRV 2023 及其三个变体。")
    if reference_captures and (args.backend != "isaac-live" or not set(methods).issubset(CRV_METHODS)):
        raise ValueError("--reference-captures 适用于使用已有图库配对采集的 CRV 实时实验。")
    isaac = Path(os.environ.get("ISAAC_SIM_PATH", "D:/Isaac/Sim")).resolve()
    if args.backend == "isaac-live" and not (isaac / "python.bat").is_file():
        raise FileNotFoundError(f"找不到 Isaac Sim 的 python.bat，请检查 ISAAC_SIM_PATH：{isaac}")
    if args.captures and args.backend != "replay":
        raise ValueError("指定已有采图目录时请选择回放模式")
    replay_root = None
    if args.backend == "replay":
        if args.captures:
            replay_root = args.captures.resolve()
        elif set(methods).intersection(CRV_METHODS) or "dvqf" in methods:
            replay_root = observation_bank(args.output, methods, budget, getattr(args, "seeds", None), full_board)
        else:
            replay_root = (COMPARISON_DESTINATION if include_arm else DESTINATION).resolve()
    if getattr(args, "seeds", None) is None:
        bank = replay_root or reference_captures
        seeds = (saved_dataset_id(bank) if bank else SEEDS[0],)
    else:
        seeds = tuple(args.seeds)
        if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
            raise ValueError("历史轮次标识须为互不重复的非负整数")
    reference_dirs = {}
    if reference_captures:
        reference_dirs = {seed: round_dataset(reference_captures.resolve(), seed, (), budget) for seed in seeds}
        reference_captures = reference_dirs[seeds[0]].parent
    key = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    trial = args.output.resolve() / key
    trial.mkdir(parents=True, exist_ok=False)
    print(f"PAIR_DIR {trial}", flush=True)
    capture_root = trial / "captures" if args.backend == "isaac-live" else replay_root
    config_path = trial / "run_config.json"
    config = dict(schema_version=2, status="running", started_at=timestamp(), backend=args.backend,
                  capture_root=str(capture_root) if capture_root else None, seeds=seeds, methods=methods,
                  budget=budget, heldout_per_seed=6, model_id=MODEL_ID, urdf_sha256=URDF_SHA256,
                  sigma_pixel_px=PIXEL_SIGMA_PX, sigma_axial_depth_m=DEPTH_SIGMA_M,
                  solvers={m:("AX=XB + nonlinear refinement" if m == "dvqf" else
                              "CVG25 Nelder-Mead + SVD" if m in RGBD_METHODS else "Park-Martin") for m in methods},
                  depth_scale_initial=1.0,
                  python=platform.python_version(), opencv=cv2.__version__, run_folders={},
                  source_sha256={}, manifests_sha256={})
    config["full_board"] = full_board
    if reference_dirs:
        config["reference_captures"] = str(reference_captures)
        config["reference_manifests_sha256"] = {str(seed): sha256((p/"manifest.json").read_bytes()).hexdigest()
                                                for seed, p in reference_dirs.items()}
    save_config(config_path, config)
    try:
        from .cvg25_gain_audit import audit_trial
        from .paired_report import generate_report
        import matplotlib.pyplot  # Check the desktop plotting runtime before starting Isaac.
        config["packages"] = {name:version(name) for name in ("numpy","scipy","matplotlib","Pillow")}
        crv_methods = set(methods).intersection(CRV_METHODS)
        method_sources = (["crv2023"] if crv_methods else []) + (
            ["dvqf"] if {"dvqf", "cvg25_dvqf"}.intersection(methods) else [])
        if crv_methods - {"crv2023"}:
            method_sources.append("crv_variants")
        if full_board:
            method_sources.append("crv_board_visibility")
        quality_model = None
        if {"crv2023_quality", "crv2023_quality_anneal"}.intersection(methods):
            method_sources.append("crv_quality")
            source_model = Path(find_spec(__package__ + ".crv_quality").origin).with_name("crv_quality_model.json")
            if replay_root or reference_dirs:
                first_bank = (reference_dirs[seeds[0]] if reference_dirs else
                              round_dataset(replay_root, seeds[0], methods, budget, full_board))
                original_trial = first_bank.parent.parent
                original_config = original_trial / "run_config.json"
                if original_config.is_file():
                    recorded = json.loads(original_config.read_text(encoding="utf-8-sig")).get("quality_model")
                    if recorded:
                        source_model = original_trial / recorded["file"]
                        if sha256(source_model.read_bytes()).hexdigest() != recorded["sha256"]:
                            raise ValueError("已保存的质量模型与采图时的指纹不一致。")
            quality_model = trial / "crv_quality_model.json"
            model_bytes = source_model.read_bytes()
            quality_model.write_bytes(model_bytes)
            config["quality_model"] = dict(file=quality_model.name, sha256=sha256(model_bytes).hexdigest())
        if "dvqf" in methods:
            method_sources.append("dvqf_observations")
        if "cvg25_dvqf" in methods:
            method_sources.append("dvqf_grid")
        for name in ("paired_experiment","experiment","cvg25","cvg25_views","cvg25_nbv",*method_sources,"vision","kinematics","capture_selected",
                     "policies","model_geometry","isaac_scene","capture_cvg25_pairs","cvg25_gain_audit","paired_report"):
            source_path = Path(find_spec(__package__ + "." + name).origin)
            config["source_sha256"][name] = sha256(source_path.read_bytes()).hexdigest()
        selected_live = args.backend == "isaac-live" and (not set(methods) <= set(GRID_METHODS)
                                                         or budget < 48 or len(methods) == 1)
        if args.backend == "isaac-live":
            version_file = isaac / "VERSION"
            if version_file.is_file():
                config["isaac_version"] = version_file.read_text(encoding="utf-8-sig").strip()
        save_config(config_path, config)
        if args.backend == "isaac-live":
            progress("正在启动 Isaac，重新采集实验数据")
            capture_fresh(isaac, seeds, capture_root, trial, methods, budget, selected_live, quality_model,
                          full_board, reference_captures)
        datasets = {}
        if capture_root is not None:
            for seed in seeds:
                datasets[seed] = round_dataset(capture_root, seed, methods, budget, full_board)
                config["manifests_sha256"][str(seed)] = sha256((datasets[seed]/"manifest.json").read_bytes()).hexdigest()
        if "custom" in methods:
            config["source_sha256"]["my_policy"] = sha256((ROOT/"my_policy.py").read_bytes()).hexdigest()
        save_config(config_path, config)
        with (trial/"runs.log").open("w", encoding="utf-8") as log:
            for index, seed in enumerate(seeds, start=1):
                for method in config["methods"]:
                    group = f"第 {index}/{len(seeds)} 组 · " if len(seeds) > 1 else ""
                    progress(f"{group}{LABELS[method]} · 预算 {budget}")
                    output = trial/"runs"/f"seed_{seed}"
                    if selected_live:
                        summaries = [s for s in output.glob(f"*_{method}/summary.json")
                                     if json.loads(s.read_text(encoding="utf-8"))["method"] == method]
                        if len(summaries) != 1:
                            raise RuntimeError(f"第 {index} 轮的 {LABELS[method]} 实时结果缺失或重复")
                        directory = summaries[0].parent
                    else:
                        options = argparse.Namespace(method=method, backend="replay" if capture_root else "pinhole",
                                                     budget=budget, seed=seed, comparison=True,
                                                     dataset=datasets.get(seed), scene_seed=seed,
                                                     output=output, progress_json=False, quality_model_path=quality_model,
                                                     full_board=full_board)
                        with redirect_stdout(log):
                            directory = run(options)
                    config["run_folders"].setdefault(str(seed), {})[method] = directory.relative_to(trial).as_posix()
                    save_config(config_path, config)
        if "cvg25_nbv" in methods and capture_root is not None:
            progress("选点已完成，正在独立测试图上检验预测增益")
            audit_trial(trial, capture_root=capture_root, capture_dirs=datasets)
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
    parser.add_argument("--backend", choices=("isaac-live","replay","pinhole"), default="isaac-live")
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=DEFAULT_GRID_METHODS)
    parser.add_argument("--budget", type=int, default=48)
    parser.add_argument("--seeds", nargs="+", type=int, help="Data round IDs for paired comparisons")
    parser.add_argument("--captures", type=Path, help="Saved bank containing seed_N subdirectories (replay)")
    parser.add_argument("--full-board", action="store_true", help="Constrain active CRV views to the entire printed board")
    parser.add_argument("--reference-captures", type=Path,
                        help="Share matching commands and holdout images with an existing bank (Isaac live)")
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS / "full_board")
    experiment(parser.parse_args())


if __name__ == "__main__":
    main()
