"""Append-only, per-condition calibration photo libraries."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from uuid import uuid4


DEFAULT_LIBRARY_ROOT = Path(__file__).resolve().parents[1] / "datasets" / "quality_libraries"
CAPTURE_LABELS = {"pinhole": "Pinhole simulation", "isaac-live": "Isaac RTX live", "live-camera": "Live camera"}
FRESH_BACKENDS = {label: backend for backend, label in CAPTURE_LABELS.items()}
_CONDITION_FIELDS = ("backend", "robot_version", "camera", "lens", "resolution", "K", "board")
_FIELD_NAMES = ("采集方式", "机械臂型号", "相机", "镜头", "分辨率", "相机内参", "标定板")


def condition_metadata(backend, robot_version, *, note="", adapter=None):
    """Read an adapter's device identifiers; the current solver uses fixed board and camera geometry."""
    import numpy as np
    from .vision import IMAGE_SIZE, K, MARKER_M, SQUARE_M, _board
    if adapter is not None:
        backend = getattr(adapter, "capture_backend", "live-camera")
    if backend not in CAPTURE_LABELS:
        raise ValueError(f"未知的工况库采集方式：{backend}")
    cameras = {"pinhole": "针孔仿真相机", "isaac-live": "Isaac Sim 腕部相机"}
    cols, rows = _board().getChessboardSize()
    board = (f"ChArUco {cols}×{rows} · DICT_4X4_50 · "
             f"方格 {SQUARE_M * 1000:g} mm · 标记 {MARKER_M * 1000:g} mm")
    lens = "针孔投影" if backend in cameras else "未记录"
    condition = dict(backend=backend, robot_version=str(getattr(robot_version, "version", robot_version)),
                     camera=cameras.get(backend, "未记录"), lens=lens, resolution=list(IMAGE_SIZE),
                     K=K.tolist(), board=board, note=note)
    declared = getattr(adapter, "quality_condition", {})
    if not isinstance(declared, dict):
        raise ValueError("相机适配器的 quality_condition 应为字典。")
    for key in ("camera", "lens", "note"):
        if key in declared and (key != "note" or not note):
            condition[key] = str(declared[key])
    for key in ("K", "resolution", "board"):
        if key in declared and not np.array_equal(condition[key], declared[key]):
            raise ValueError(f"相机适配器声明的 {key} 与当前求解器的标定配置不同。")
    return condition


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _dump(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
            + "\n").encode("utf-8")


def publish_directory(staged, destination):
    """Atomically publish, retrying brief sharing violations seen on Windows."""
    for delay in (0.02, 0.04, 0.08, 0.16, 0.32, 0.64):
        try:
            return staged.rename(destination)
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32) or destination.exists():
                raise
            sleep(delay)
    return staged.rename(destination)


def create_library(root, condition):
    for key in _CONDITION_FIELDS:
        if key not in condition:
            raise ValueError(f"工况缺少 {key}")
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    now = datetime.now().astimezone()
    library = root / f"{now:%Y%m%d_%H%M%S}_{uuid4().hex[:12]}"
    with TemporaryDirectory(prefix=".pending-", dir=root) as tmp:
        stage = Path(tmp) / "library"
        (stage / "batches").mkdir(parents=True)
        (stage / "library.json").write_bytes(_dump(dict(
            format="handeye-quality-library", version=1, created_at=now.isoformat(), condition=condition)))
        publish_directory(stage, library)
    return library


def _manifest(path, condition=None):
    data = _read(path / "library.json")
    if not isinstance(data, dict) or data.get("format") != "handeye-quality-library" or data.get("version") != 1:
        raise ValueError(f"目录不是受支持的工况照片库：{path}")
    stored = data.get("condition")
    if not isinstance(stored, dict) or not all(key in stored for key in _CONDITION_FIELDS):
        raise ValueError(f"工况照片库元数据不完整：{path}")
    if condition is not None:
        for key, label in zip(_CONDITION_FIELDS, _FIELD_NAMES):
            if stored[key] != condition[key]:
                raise ValueError(f"工况库的{label}与本次采集不一致：{stored[key]} / {condition[key]}")
    return data


def _batches(path):
    # An atomic directory rename publishes all files. Unpublished staging folders
    # are outside batches/, and published batches are never modified.
    published = [(folder, _read(folder / "batch.json")) for folder in (path / "batches").glob("batch_*")]
    published.sort(key=lambda item: (item[1]["captured_at"], item[1]["batch_id"]))
    return published


def match_capture_condition(path, condition):
    """Check the setup before moving the robot and inherit the library's operator note."""
    stored = _manifest(Path(path), condition)["condition"]
    return dict(condition, note=condition.get("note") or stored.get("note", ""))


def library_info(path, *, condition=None):
    path = Path(path)
    manifest = _manifest(path, condition)
    batches = _batches(path)
    last = datetime.fromisoformat(batches[-1][1]["captured_at"]).astimezone().isoformat() if batches else None
    return dict(condition=manifest["condition"], created_at=manifest["created_at"], batch_count=len(batches),
                frame_count=sum(batch["frame_count"] for _, batch in batches),
                last_capture=last)


def load_snapshot(path, *, condition=None):
    """Read one frozen, portable sequence of model rows, without opening photos."""
    path = Path(path)
    _manifest(path, condition)
    batch_ids, samples = [], []
    for folder, batch in _batches(path):
        rows = _read(folder / "online_quality_samples.json")
        if len(rows) != batch["frame_count"]:
            raise ValueError(f"工况库批次样本数不符：{folder}")
        batch_ids.append(batch["batch_id"])
        samples.extend(rows)
    return dict(batch_ids=batch_ids, samples=samples)


def append_batch(path, run_folder, *, batch_id=None, samples=None, legacy_import=False):
    """Publish one finished capture. Retrying identical content reuses its batch."""
    path, run = Path(path), Path(run_folder)
    summary, actions = _read(run / "summary.json"), _read(run / "actions.json")
    condition = _manifest(path, summary.get("quality_condition"))["condition"]
    if FRESH_BACKENDS.get(summary["backend"]) != condition["backend"]:
        raise ValueError("本批次的采集方式与工况库不同。")
    if summary["K"] != condition["K"] or str(summary["robot_version"]) != condition["robot_version"]:
        raise ValueError("本批次的相机内参或机械臂型号与工况库不同。")
    if samples is None:
        samples = _read(run / "online_quality_samples.json")
    ids = [action["id"] for action in actions]
    if (not actions or len(ids) != len(set(ids)) or len(actions) != summary["budget"]
            or set(ids).intersection(summary["heldout_ids"]) or len(samples) != len(actions)):
        raise ValueError("标定批次缺少采样、重复采样或混入验证视点。")
    for attempt, (view_id, row) in enumerate(zip(ids, samples), start=1):
        if row["attempt"] != attempt or row["view_id"] != view_id:
            raise ValueError(f"第 {attempt} 拍的视点与训练记录不符。")

    with TemporaryDirectory(prefix=".pending-", dir=path) as tmp:
        stage = Path(tmp) / "batch"
        (stage / "images").mkdir(parents=True)
        hashes = {}

        def save(name, content):
            (stage / name).write_bytes(content)
            hashes[name] = sha256(content).hexdigest()

        save("online_quality_samples.json", _dump(samples))
        save("actions.json", _dump(actions))
        audit = run / "online_quality.jsonl"
        if audit.is_file():
            save(audit.name, audit.read_bytes())
        newest_image = 0.
        for view_id in ids:
            image = f"images/view_{view_id:03d}.png"
            source = run / image
            save(image, source.read_bytes())
            newest_image = max(newest_image, source.stat().st_mtime)

        keys = ("method", "seed", "backend", "robot_version", "K", "T_gripper_camera", "T_base_board",
                "online_quality_rule", "quality_condition")
        metadata = {k: summary[k] for k in keys if k in summary}
        # Do not bring validation results or ground truth into the training library.
        fingerprint = sha256(_dump([metadata, hashes])).hexdigest()
        if legacy_import:
            # A pre-library run has no durable batch ID. Its directory may be
            # renamed, and the same basename may occur on several workstations.
            # Use captured observations, independent of numerical reconstruction.
            captured_hashes = {k: v for k, v in hashes.items() if k == "actions.json" or k.startswith("images/")}
            labels = [[row["success"], row["corners"]] for row in samples]
            setup = {k: metadata[k] for k in ("method", "seed", "backend", "robot_version", "K") if k in metadata}
            batch_id = "legacy-" + sha256(_dump([setup, captured_hashes, labels])).hexdigest()
            # Previous versions stored the folder name as the ID and the full
            # content digest in batch.json. Keep those published IDs usable.
            for _, previous in _batches(path):
                if previous["batch_id"] == batch_id or previous["sha256"] == fingerprint:
                    return previous["batch_id"]
        elif batch_id is None:
            batch_id = run.name
        target = path / "batches" / ("batch_" + sha256(batch_id.encode("utf-8")).hexdigest()[:24])
        captured = datetime.fromtimestamp(newest_image, timezone.utc).isoformat()
        (stage / "batch.json").write_bytes(_dump(dict(batch_id=batch_id, captured_at=captured,
            frame_count=len(ids), source_run=run.name, capture=metadata, sha256=fingerprint)))
        try:
            publish_directory(stage, target)
        except OSError:
            if not target.is_dir():
                raise
            previous = _read(target / "batch.json")
            if previous["batch_id"] != batch_id or (not legacy_import and previous["sha256"] != fingerprint):
                raise ValueError(f"批次标识已被不同的采集记录使用：{batch_id}")
    return batch_id
