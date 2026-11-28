"""Record operator advisories from saved acquisition images and desktop frame events."""
from contextlib import redirect_stdout
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from .experiment import run
from .quality_alarm import assess_image
from .vision import cv2


def emit(record, image_path, stream):
    payload = dict(record, image_path=str(image_path.resolve()))
    print("QUALITY_ALARM " + json.dumps(payload, ensure_ascii=False, allow_nan=False), file=stream, flush=True)


def append_record(directory, record):
    with (directory / "quality_alarm.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def unavailable(error):
    return dict(status="unavailable", message="本拍图像的码块质量检查未能完成。", detail=str(error),
                low_features=[], decoded=None, scored_markers=None, weak_scores=None, pnp=None)


def assess(rgb):
    try:
        return assess_image(rgb)
    except (ValueError, cv2.error) as error:
        return unavailable(error)


def bank_frame(seed, attempt, view_id, rgb, image_path):
    """Report the shared training exposure as soon as the bank camera saves it."""
    record = dict(seed=seed, method="capture", attempt=attempt, view_id=view_id, **assess(rgb))
    append_record(image_path.parent, record)
    emit(record, image_path, sys.stdout)


class RunAlarms:
    """Within a seed reuse the assessment of a shared exposure across all methods."""

    def __init__(self, bank=None):
        self.seen = {}
        self.bank = {}
        if bank is not None:
            with (bank / "quality_alarm.jsonl").open(encoding="utf-8") as handle:
                self.bank = {row["view_id"]: row for row in map(json.loads, handle)}

    def record(self, directory, frame, seed, method, stream):
        view_id = frame["view_id"]
        image_path = directory / "images" / f"view_{view_id:03d}.png"
        if view_id in self.bank:
            # Already announced in physical acquisition order, before the method used this bank.
            record = dict(self.bank[view_id], method=method, attempt=frame["attempt"])
        else:
            try:
                encoded = image_path.read_bytes()
                key = (tuple(frame["q"]), sha256(encoded).digest())
                new = key not in self.seen
                if new:
                    image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        raise OSError(f"Cannot decode acquisition image {image_path}")
                    self.seen[key] = assess(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                assessment = self.seen[key]
            except (OSError, cv2.error) as error:
                new, assessment = True, unavailable(error)
            record = dict(seed=seed, method=method, attempt=frame["attempt"], view_id=view_id, **assessment)
            if new:
                emit(record, image_path, stream)
        append_record(directory, record)

    def run(self, options, camera=None, *, log=None):
        """Listen to the solver's existing synchronous FRAME output after the PNG is written."""
        stream = sys.stdout
        options.progress_json = True
        sink = _FrameLog(log or stream, self, options, stream)
        with redirect_stdout(sink):
            return run(options, camera)


class _FrameLog:
    def __init__(self, log, alarms, options, notifications):
        self.log, self.alarms, self.options = log, alarms, options
        self.notifications = notifications
        self.partial = ""
        self.directory = None

    def write(self, text):
        self.log.write(text)
        lines = (self.partial + text).split("\n")
        self.partial = lines.pop()
        for line in lines:
            if line.startswith("Backend: "):
                self.directory = Path(line.split("; output: ", 1)[1])
            elif line.startswith("FRAME "):
                self.alarms.record(self.directory, json.loads(line[6:]), self.options.seed,
                                   self.options.method, self.notifications)
        return len(text)

    def flush(self):
        self.log.flush()
