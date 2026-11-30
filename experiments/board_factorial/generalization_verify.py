"""Audit raw images, wrist poses and calibration estimates at 12, 24 and 48 shots."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from handeye.crv_board_pose import refine
from handeye.experiment import fit, reprojection_rmse
from handeye.kinematics import RobotModel
from experiments.robot_809 import ROBOT_809
from handeye.policies import Candidate, project
from handeye.vision import BOARD_SIZE_M, IMAGE_SIZE, K, cv2, pose_error
from .analyze import recorded_multi_methods
from .generalization_scene import fixture_poses
from .verify import METRICS, TOLERANCE, detect, load_frame, read

CHECKPOINTS = (12, 24, 48)
METHODS = ("crv2023_quality", "crv2023_quality_anneal")
FK_TOLERANCE = 2e-5
MARGIN_TOLERANCE_PX = 1e-7
WIDTH, HEIGHT = BOARD_SIZE_M
OUTLINE = np.array([[0., 0., 0.], [WIDTH, 0., 0.], [WIDTH, HEIGHT, 0.], [0., HEIGHT, 0.]])


def rigid_pose(value):
    pose = np.asarray(value, dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("Invalid rigid transform shape or entries")
    rotation = pose[:3, :3]
    np.testing.assert_allclose(pose[3], [0., 0., 0., 1.], atol=1e-8, rtol=0)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
    np.testing.assert_allclose(np.linalg.det(rotation), 1., atol=1e-5, rtol=0)
    return pose


def check_holdout(root, robot):
    manifest = read(root / "manifest.json")
    ids = sorted(manifest["holdout_ids"])
    rows = {v["id"]: v for v in manifest["views"]}
    if len(ids) != 6 or sorted(rows) != ids or len(manifest["views"]) != len(ids):
        raise ValueError(f"Expected six distinct reserved views in {root}")
    commands, usable = set(), {}
    max_fk_error = 0.
    digest = sha256()
    for i in ids:
        row = rows[i]
        raw = (root / row["image"]).read_bytes()
        rgb_sha = sha256(raw)
        if row.get("role", "holdout") != "holdout" or rgb_sha.hexdigest() != row["rgb_sha256"]:
            raise ValueError(f"Wrong holdout role or RGB hash in {root}/{i}")
        digest.update(json.dumps([i, row["q"], row["T_measured"]]).encode())
        digest.update(rgb_sha.digest())
        q = np.asarray(row["q"], dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all() or tuple(q) in commands:
            raise ValueError(f"Invalid or duplicate holdout command in {root}/{i}")
        commands.add(tuple(q))
        fk = robot.flange(q)
        measured = rigid_pose(row["T_measured"])
        error = float(np.max(np.abs(measured - fk)))
        np.testing.assert_allclose(rigid_pose(row["T_base_gripper"]), fk, atol=FK_TOLERANCE, rtol=0)
        if error > FK_TOLERANCE:
            raise ValueError(f"Holdout TCP/FK mismatch of {error} in {root}/{i}")
        max_fk_error = max(max_fk_error, error)
        obs, _ = detect(raw, Candidate(i, q, measured))
        if obs is not None:
            usable[i] = obs
    return ids, digest.hexdigest(), usable, commands, max_fk_error


def training_frame(root, key, robot, held_commands, truth, board):
    obs, count, fk_error = load_frame(root, key, robot, held_commands)
    if not np.isfinite(fk_error):
        raise ValueError(f"Nonfinite wrist FK at {root}/{key}")
    measured = obs.view.T_base_gripper if obs else read(root / (key + ".json"))["T_measured"]
    uv, depth = project(rigid_pose(measured), truth, board, OUTLINE)
    if np.min(depth) <= 0. or not np.isfinite(uv).all():
        raise ValueError(f"Invalid board outline projection at {root}/{key}")
    margin = float(np.minimum(uv, np.asarray(IMAGE_SIZE) - 1 - uv).min())
    return obs, count, fk_error, margin


def reconstruct(observations, held, truth):
    # Episode retains the most recent solvable estimate if subsequent captures or fits fail.
    for end in range(len(observations), 2, -1):
        prefix = observations[:end]
        try:
            X, Y = fit(prefix)
            X, Y = refine(prefix, X, Y, K)
        except ValueError:
            continue
        return (*pose_error(X, truth), reprojection_rmse(held, X, Y))
    return None, None, None


def check_cell(path, scene, seed, method, condition, holdout, get_frame, truth):
    run = read(path)
    ids, digest, held, _, _ = holdout
    rows = run["rows"]
    count = CHECKPOINTS[-1]
    if (run["seed"] != seed or run["method"] != method or run["full_board"] != (condition == "on")
            or run["holdout_sha256"] != digest or sorted(run["heldout_ids"]) != ids
            or [row["attempt"] for row in rows] != list(range(1, count + 1))
            or len({row["frame"] for row in rows}) != count):
        raise ValueError(f"Invalid trajectory or holdout reference in {path}")
    held_ids_match = sorted(run["usable_holdout_ids"]) == sorted(held)
    observations, corner_mismatches, checks, margins = [], [], [], []
    margin_error = 0.
    for row in rows:
        obs, corners, _, margin = get_frame(row["frame"])
        shot = row["attempt"]
        if obs is not None:
            observations.append(obs)
        if row["corner_count"] != corners or row["success"] != (obs is not None):
            corner_mismatches.append(dict(shot=shot, recorded_corners=row["corner_count"],
                                          detected_corners=corners, recorded_success=row["success"],
                                          detected_success=obs is not None))
        margins.append(margin)
        saved_margin = float(row["actual_margin_px"])
        if not np.isfinite(saved_margin):
            raise ValueError(f"Nonfinite recorded board margin in {path} at shot {shot}")
        margin_error = max(margin_error, abs(saved_margin - margin))
        if shot in CHECKPOINTS:
            values = reconstruct(observations, list(held.values()), truth)
            saved = [row[m] for m in METRICS]
            differences = [abs(a - b) if a is not None and b is not None else None
                           for a, b in zip(values, saved, strict=True)]
            matched = all((a is None and b is None) if d is None else np.isfinite(d) and d <= tol
                          for a, b, d, tol in zip(values, saved, differences, TOLERANCE, strict=True))
            checks.append(dict(shots=shot, valid_training_frames=len(observations),
                               full_board_attempts=sum(v >= 0 for v in margins), min_margin_px=min(margins),
                               reconstructed=dict(zip(METRICS, values)), recorded=dict(zip(METRICS, saved)),
                               absolute_differences=dict(zip(METRICS, differences)), matched=bool(matched)))
    matched = held_ids_match and not corner_mismatches and margin_error <= MARGIN_TOLERANCE_PX
    return dict(scene=scene, seed=seed, condition=condition, method=method, holdout_sha256=digest,
                usable_holdout_ids_match=held_ids_match, saved_usable_holdout_ids=run["usable_holdout_ids"],
                detected_usable_holdout_ids=sorted(held), raw_detection_mismatches=corner_mismatches,
                max_margin_difference_px=margin_error, checkpoints=checks,
                matched=matched and all(c["matched"] for c in checks))


def verify(trial):
    config = read(trial / "protocol.json")
    scenes, seeds = config["scenarios"], config["seeds"]
    methods = recorded_multi_methods(config, METHODS)
    if (config["budget"] != CHECKPOINTS[-1]
            or not scenes or not seeds or len(set(scenes)) != len(scenes) or len(set(seeds)) != len(seeds)):
        raise ValueError("Inconsistent protocol for the generalization test")
    robot = RobotModel(robot_version=ROBOT_809)
    cells = []
    held_commands_by_seed = {}
    training_images = heldout_images = usable_heldouts = 0
    max_train_fk = max_held_fk = 0.
    for scene in scenes:
        geometry = read(trial / scene / "truth.json")
        truth = rigid_pose(geometry["T_gripper_camera"])
        board = rigid_pose(geometry["T_base_board"])
        expected_truth, expected_board = fixture_poses(scene)
        np.testing.assert_allclose(truth, expected_truth, atol=1e-8, rtol=0)
        np.testing.assert_allclose(board, expected_board, atol=1e-8, rtol=0)
        for seed in seeds:
            directory = trial / scene / f"seed_{seed}"
            held = check_holdout(directory / "holdout", robot)
            if held_commands_by_seed.setdefault(seed, held[3]) != held[3]:
                raise ValueError(f"Holdout commands differ across scenes for seed {seed}")
            heldout_images += len(held[0])
            usable_heldouts += len(held[2])
            max_held_fk = max(max_held_fk, held[4])
            cache = {}

            def get_frame(key):
                if key not in cache:
                    cache[key] = training_frame(directory / "frames", key, robot, held[3], truth, board)
                return cache[key]

            for condition in ("off", "on"):
                for method in methods:
                    path = directory / condition / method / "run.json"
                    cells.append(check_cell(path, scene, seed, method, condition, held, get_frame, truth))
            training_images += len(cache)
            max_train_fk = max(max_train_fk, max(frame[2] for frame in cache.values()))
    checkpoints = [c for cell in cells for c in cell["checkpoints"]]
    maximum = {m: max((c["absolute_differences"][m] for c in checkpoints
                       if c["absolute_differences"][m] is not None), default=None) for m in METRICS}
    return dict(acquisition_opencv=config.get("opencv"), verification_opencv=cv2.__version__,
                scenarios=scenes, seeds=seeds, completed_cells_checked=len(cells), checkpoints_checked=len(checkpoints),
                resolved_checkpoints=sum(c["reconstructed"][METRICS[0]] is not None for c in checkpoints),
                total_attempts=len(cells) * CHECKPOINTS[-1], unique_training_images=training_images,
                unique_holdout_images=heldout_images, usable_holdout_images=usable_heldouts,
                max_training_fk_matrix_entry_error=max_train_fk, max_holdout_fk_matrix_entry_error=max_held_fk,
                fk_tolerance=FK_TOLERANCE, max_margin_difference_px=max(c["max_margin_difference_px"] for c in cells),
                margin_tolerance_px=MARGIN_TOLERANCE_PX, metric_tolerance=dict(zip(METRICS, TOLERANCE)),
                max_absolute_metric_differences=maximum, all_checked_match=all(c["matched"] for c in cells), cells=cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.trial)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "cells"}, indent=2))
    if not result["all_checked_match"]:
        raise SystemExit(1)
