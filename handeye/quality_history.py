"""Freeze the training input of a capture so future library appends cannot affect replay."""
from hashlib import sha256
import json
from pathlib import Path

from . import quality_library


FILENAME = "online_quality_history.json"


def add_library_arguments(parser):
    parser.add_argument("--quality-library", type=Path, help="Use and append to this condition photo library")
    parser.add_argument("--condition-note", default="", help="Lighting or setup notes for a new library")


def validate_library_options(args, online, replay):
    selected = getattr(args, "quality_library", None)
    note = getattr(args, "condition_note", "")
    if (selected or note) and (not online or replay):
        raise ValueError("工况照片库适用于在线质量评估的新采集。回放会读取原始采集保存的训练记录。")
    if selected and note:
        raise ValueError("工况备注用于新建照片库。复用时沿用所选库的工况。")


def prepare_history(args, backend, model, *, condition=None):
    if condition is None:
        condition = quality_library.condition_metadata(backend, model, note=getattr(args, "condition_note", ""))
    path = getattr(args, "quality_library", None)
    if path is None:
        path = quality_library.create_library(quality_library.DEFAULT_LIBRARY_ROOT, condition)
    path = Path(path).resolve()
    history = quality_library.load_snapshot(path, condition=condition)
    return path, history


def save_history(directory, history):
    raw = json.dumps(history, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    (directory / FILENAME).write_bytes(raw)
    return dict(file=FILENAME, sha256=sha256(raw).hexdigest(),
                batch_count=len(history["batch_ids"]), frame_count=len(history["samples"]))


def read_history(directory, record):
    if record is None:  # Legacy captures always started with an empty model.
        return dict(batch_ids=[], samples=[])
    if record.get("file") != FILENAME:
        raise ValueError("采图记录中的在线训练快照文件名无效。")
    raw = (directory / FILENAME).read_bytes()
    if sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("在线训练快照与采图时的指纹不一致。")
    return json.loads(raw)
