"""Import a completed online-quality acquisition into a condition photo library."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.board_factorial.online_quality import HEADS
from experiments.board_factorial.policy import ONLINE_METHOD
from experiments.board_factorial.quality import _features
from .quality_library import (DEFAULT_LIBRARY_ROOT, FRESH_BACKENDS, append_batch, condition_metadata, create_library,
                              library_info, publish_directory)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def discover_runs(path):
    """Find fresh online method runs in a single run, seed, runs/, or paired experiment directory."""
    path = Path(path).resolve()
    if not path.is_dir():
        raise ValueError(f"找不到采集目录：{path}")
    if (path / "summary.json").is_file():
        candidates = [path / "summary.json"]
    elif (path / "runs").is_dir():
        candidates = sorted((path / "runs").glob("seed_*/*/summary.json"))
    elif path.name.startswith("seed_"):
        candidates = sorted(path.glob("*/summary.json"))
    else:
        candidates = sorted(path.glob("seed_*/*/summary.json"))
    runs = []
    for file in candidates:
        summary = _read(file)
        if summary.get("method") == ONLINE_METHOD and summary.get("backend") in FRESH_BACKENDS:
            runs.append(file.parent)
    if not runs:
        raise ValueError(f"该目录中没有在线质量评估的原始采集轮次：{path}")
    return runs


def _bootstrap_estimate(run, summary):
    # Checkpoints are chronological post-shot fits. The selected calibration
    # depends on validation images, so it cannot supply training geometry.
    path = run / "checkpoints.json"
    if path.is_file():
        for record in _read(path):
            if record["T_gripper_camera"] is not None and record["T_base_board"] is not None:
                return record, "first_checkpoint"
    return summary, "final_training_estimate"


def _legacy_samples(run, summary):
    with (run / "online_quality.jsonl").open(encoding="utf-8-sig") as stream:
        audit = [json.loads(line) for line in stream if line.strip()]
    actions = _read(run / "actions.json")
    estimate, origin = _bootstrap_estimate(run, summary)
    intrinsics = np.asarray(summary["K"])
    samples = []
    for action, row in zip(actions, audit, strict=True):
        if row["view_id"] != action["id"]:
            raise ValueError("在线评估日志的拍摄顺序与实际采集位姿不一致。")
        sample = {key: row[key] for key in ("attempt", "view_id", "success", "corners", "features", "visible_corners")}
        sample["before"] = {name: {key: row[name][key] for key in ("prediction", "reference")} for name in HEADS}
        sample["geometry_source"] = "before" if row["features"] is not None else None
        if row["features"] is None and estimate["T_gripper_camera"] is not None and estimate["T_base_board"] is not None:
            tcp = np.asarray(action["T_base_gripper"])
            camera_board = np.linalg.solve(tcp @ estimate["T_gripper_camera"], estimate["T_base_board"])
            geometry, count = _features(camera_board, intrinsics)
            sample.update(features=geometry[0].tolist(), visible_corners=int(count[0]),
                          geometry_source="bootstrap", bootstrap_estimate=origin)
        samples.append(sample)
    return samples


def import_run(run, *, library=None, root=DEFAULT_LIBRARY_ROOT, note=""):
    run = Path(run).resolve()
    destination = Path(root if library is None else library).resolve()
    if destination.is_relative_to(run):
        raise ValueError("照片库的保存位置必须在原始采集目录之外。")
    summary = _read(run / "summary.json")
    backend = FRESH_BACKENDS.get(summary["backend"])
    if backend is None or summary["method"] != ONLINE_METHOD:
        raise ValueError("请选择在线质量评估方法的一次原始采集记录。")
    if "quality_condition" in summary:
        condition = dict(summary["quality_condition"])
        if note:
            condition["note"] = note
    else:
        condition = condition_metadata(backend, summary["robot_version"], note=note)
        condition["K"] = summary["K"]
    batch_id = summary.get("quality_library_batch")
    samples = None if (run / "online_quality_samples.json").is_file() else _legacy_samples(run, summary)
    if library is not None:
        if note:
            raise ValueError("工况备注用于新建照片库。复用时沿用所选库的工况。")
        library_info(destination, condition=condition)
        append_batch(destination, run, batch_id=batch_id, samples=samples, legacy_import=batch_id is None)
        return destination

    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination, prefix=".pending-") as tmp:
        staged = create_library(tmp, condition)
        append_batch(staged, run, batch_id=batch_id, samples=samples, legacy_import=batch_id is None)
        return publish_directory(staged, destination / staged.name)


def main():
    parser = argparse.ArgumentParser(description="把一轮或多轮在线质量评估原始采集导入同一工况照片库。")
    parser.add_argument("runs", type=Path, nargs="+", help="单轮采集目录或包含多个轮次的配对实验目录")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--library", type=Path, help="工况相同的已有照片库目录")
    target.add_argument("--root", type=Path, default=DEFAULT_LIBRARY_ROOT, help="新库的父目录")
    parser.add_argument("--note", default="", help="新库的现场工况备注")
    args = parser.parse_args()
    destination = args.library
    if destination is not None and args.note:
        parser.error("工况备注用于创建新库。向已有库导入时请省略 --note。")
    try:
        sources = dict.fromkeys(run for directory in args.runs for run in discover_runs(directory))
        for run in sources:
            if destination is None:
                destination = import_run(run, root=args.root, note=args.note)
            else:
                import_run(run, library=destination)
            print(f"已归入工况库 {destination} ← {run}")
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"导入失败：{exc}\n")
    info = library_info(destination)
    print(f"照片库 {destination}\n共 {info['batch_count']} 批，{info['frame_count']} 张标定照片")


if __name__ == "__main__":
    main()
