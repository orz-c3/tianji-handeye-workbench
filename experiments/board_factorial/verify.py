"""Re-detect saved RGB images and independently reconstruct final multi-corner estimates."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from handeye.crv_board_pose import refine
from handeye.experiment import fit, reprojection_rmse
from handeye.kinematics import RobotModel
from experiments.robot_809 import ROBOT_809
from handeye.policies import Candidate, Observation
from handeye.vision import K, board_from_corners, cv2, detect_corners, pose_error

ROOT = Path(__file__).resolve().parents[2]
METRICS = ("translation_mm", "rotation_deg", "heldout_rmse_px")
TOLERANCE = np.array([2e-5, 2e-5, 2e-6])


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def detect(raw, view):
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Cannot decode recorded image")
    obj, uv, ids = detect_corners(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    try:
        d = board_from_corners(obj, uv, ids)
    except ValueError:
        return None, len(ids)
    return Observation(view, d.T_camera_board, obj, uv, ids, d.reprojection_rmse_px), len(ids)


def holdouts(config, seed):
    root = ROOT / config["reference_trials"][0] / "captures" / f"seed_{seed}"
    manifest = read(root / "manifest.json")
    ids = sorted(manifest["holdout_ids"])
    digest = sha256()
    observations, commands = {}, set()
    by_id = {v["id"]: v for v in manifest["views"]}
    for i in ids:
        row = by_id[i]
        if row["role"] != "holdout":
            raise ValueError(f"Bad holdout role {seed}/{i}")
        pose = row.get("T_measured", row["T_base_gripper"])
        digest.update(json.dumps([i, row["q"], pose]).encode())
        rgb = (root / row["image"]).read_bytes()
        digest.update(sha256(rgb).digest())
        digest.update(sha256((root / row["depth"]).read_bytes()).digest())
        view = Candidate(i, np.array(row["q"]), np.array(pose))
        obs, _ = detect(rgb, view)
        if obs is not None:
            observations[i] = obs
        commands.add(tuple(view.q))
    return ids, digest.hexdigest(), observations, commands, np.array(read(root / "truth.json")["T_gripper_camera"])


def load_frame(directory, key, robot, heldout_commands):
    record = read(directory / (key + ".json"))
    raw = (directory / (key + ".png")).read_bytes()
    if sha256(raw).hexdigest() != record["rgb_sha256"]:
        raise ValueError(f"RGB fingerprint mismatch: {directory}/{key}")
    q, measured = np.array(record["q"]), np.array(record["T_measured"])
    if tuple(q) in heldout_commands or sha256(q.astype("<f8").tobytes()).hexdigest()[:32] != key:
        raise ValueError(f"Invalid calibration command: {directory}/{key}")
    fk_error = float(np.max(np.abs(robot.flange(q) - measured)))
    if fk_error > 2e-5:
        raise ValueError(f"FK/motion mismatch {fk_error} in {directory}/{key}")
    obs, count = detect(raw, Candidate(-1, q, measured))
    return obs, count, fk_error


def verify(trial):
    config = read(trial / "protocol.json")
    reference = read(ROOT / config["reference_trials"][0] / "run_config.json")
    robot = RobotModel(robot_version=ROBOT_809)
    details, training_images, attempts, fk_max = [], 0, 0, 0.
    maximum = np.zeros(len(METRICS))
    for seed in reference["seeds"]:
        root = trial / f"seed_{seed}"
        files = sorted(root.glob("*/*/run.json"))
        if not files:
            continue
        ids, digest, test, held_commands, truth = holdouts(config, seed)
        cache = {}
        for file in files:
            run = read(file)
            rows = run["rows"]
            if (run["holdout_sha256"] != digest or sorted(run["heldout_ids"]) != ids
                    or sorted(run["usable_holdout_ids"]) != sorted(test) or run["seed"] != seed
                    or run["method"] != file.parent.name or run["full_board"] != (file.parents[1].name == "on")
                    or [r["attempt"] for r in rows] != list(range(1, config["budget"] + 1))
                    or len({r["frame"] for r in rows}) != config["budget"]):
                raise ValueError(f"Invalid saved trajectory {file}")
            observations, mismatches = [], []
            for row in rows:
                key = row["frame"]
                if key not in cache:
                    cache[key] = load_frame(root / "frames", key, robot, held_commands)
                obs, count, fk_error = cache[key]
                fk_max = max(fk_max, fk_error)
                if obs is not None:
                    observations.append(obs)
                if row["corner_count"] != count or row["success"] != (obs is not None):
                    mismatches.append(dict(shot=row["attempt"], recorded_corners=row["corner_count"],
                                           detected_corners=count, recorded_success=row["success"], success=obs is not None))
            X, Y = fit(observations)
            X, Y = refine(observations, X, Y, K)
            t, r = pose_error(X, truth)
            values = np.array([t, r, reprojection_rmse(list(test.values()), X, Y)])
            errors = np.abs(values - [rows[-1][m] for m in METRICS])
            if not np.all(np.isfinite(errors)):
                raise ValueError(f"Invalid reconstructed calibration in {file}")
            maximum = np.maximum(errors, maximum)
            details.append(dict(seed=seed, condition=file.parents[1].name, method=run["method"],
                                matched=not mismatches and bool(np.all(errors <= TOLERANCE)),
                                raw_detection_mismatches=mismatches, valid=len(observations),
                                absolute_metric_differences=dict(zip(METRICS, errors))))
            attempts += len(rows)
        training_images += len(cache)
    expected = len(config["methods"]) * 2 * len(reference["seeds"])
    return dict(opencv=cv2.__version__, completed_cells_checked=len(details), expected_cells=expected,
                all_cells_complete=len(details) == expected, unique_training_images=training_images,
                total_attempts=attempts, max_fk_matrix_entry_error=fk_max, tolerance=dict(zip(METRICS, TOLERANCE)),
                max_absolute_metric_differences=dict(zip(METRICS, maximum)), all_checked_match=bool(details)
                and all(d["matched"] for d in details), cells=details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = verify(args.trial)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in data.items() if k != "cells"}, indent=2))
    if not data["all_checked_match"]:
        raise SystemExit(1)
