"""Re-detect the two arms' Isaac images and independently reconstruct all three endpoints."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.board_factorial.generalization_scene import fixture_poses
from experiments.board_factorial.generalization_verify import (
    CHECKPOINTS, check_cell, check_holdout, rigid_pose, training_frame,
)
from experiments.board_factorial.pool import build_pool
from experiments.board_factorial.quality import MODEL as FRAME_MODEL
from experiments.board_factorial.verify import METRICS, ROOT, TOLERANCE, read
from handeye.kinematics import RobotModel
from experiments.robot_809 import ROBOT_809
from handeye.vision import K, _board, cv2
from .model import MODEL as MARKER_MODEL, _features, geometry


def historical_digests(protocol):
    """Match exact image bytes in the datasets eligible to fit or validate either frozen model."""
    hashes = set()
    for path in (FRAME_MODEL, MARKER_MODEL):
        expected = protocol["code"][path.relative_to(ROOT).as_posix()]
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen coefficients differ from the acquisition model {path}")
        model = read(path)
        used = set(model["training_seeds"]) | set(model["validation_seeds"])
        if used.intersection(protocol["seeds"]):
            raise ValueError(f"Evaluation seed used to build {path}")
    # Both fitted models use the same historical sources and seed split.
    baseline = read(FRAME_MODEL)
    for field in ("sources", "training_seeds", "validation_seeds"):
        if model[field] != baseline[field]:
            raise ValueError(f"Unexpected difference in historical data: {field}")
    for source in model["sources"]:
        manifests = list((ROOT / source).glob("seed_*/manifest.json"))
        if not manifests:
            raise FileNotFoundError(f"Historical acquisition manifests unavailable at {source}")
        for file in manifests:
            manifest = read(file)
            if manifest["seed"] not in used:
                continue
            for view in manifest["views"]:
                if "image" in view and view["id"] not in manifest["holdout_ids"]:
                    hashes.add(sha256((file.parent / view["image"]).read_bytes()).hexdigest())
    expected_count = baseline["training_rgb_images"] + baseline["independent_seed_validation"]["pnp_probability"]["held_images"]
    if len(hashes) != expected_count:
        raise ValueError("Incomplete historical image collection")
    return hashes


def marker_observations(directory, key, camera_board, detector):
    """Count correctly positioned decoded IDs among physically visible tags after capture."""
    image = cv2.imdecode(np.fromfile(directory / (key + ".png"), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {key}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, charuco, squares, ids = detector.detectBoard(gray)
    _, visible, centers, spans = _features(camera_board, K)
    board_ids = geometry()[1]
    decoded = set()
    for quad, marker_id in zip(squares, () if ids is None else ids.ravel(), strict=True):
        if marker_id not in board_ids:
            continue
        i = board_ids.index(int(marker_id))
        error_px = np.linalg.norm(quad.reshape(4, 2).mean(axis=0) - centers[0, i])
        if visible[0, i] and error_px <= max(3., .35 * spans[0, i]):
            decoded.add(int(marker_id))
    actual_count = 0 if charuco is None else len(charuco)
    squared_error = 0.
    if actual_count:
        points = _board().getChessboardCorners()[charuco.ravel()].astype(float)
        camera_points = points @ camera_board[:3, :3].T + camera_board[:3, 3]
        h = camera_points @ K.T
        squared_error = np.square(h[:, :2] / h[:, 2:] - corners.reshape(-1, 2)).sum()
    return Counter(fully_visible_markers=int(visible.sum()), decoded_fully_visible_markers=len(decoded),
                   detected_corners=actual_count, corner_squared_error_px2=float(squared_error))


def summarize(counts):
    n_markers, n_corners = counts["fully_visible_markers"], counts["detected_corners"]
    return {**counts, "visible_marker_decode_rate": counts["decoded_fully_visible_markers"] / n_markers if n_markers else None,
            "corner_rms_against_simulator_px": (counts["corner_squared_error_px2"] / n_corners)**.5 if n_corners else None}


def verify(trial):
    protocol = read(trial / "protocol.json")
    arms, scenes, seeds = protocol["arms"], protocol["scenarios"], protocol["seeds"]
    if (set(arms) != {"baseline", "marker"} or len(arms) != 2 or
            tuple(protocol["checkpoints"]) != CHECKPOINTS or protocol["budget"] != CHECKPOINTS[-1]
            or protocol["full_board"] or len(set(scenes)) != len(scenes) or len(set(seeds)) != len(seeds)):
        raise ValueError("Invalid paired marker-quality experiment protocol")
    historical = historical_digests(protocol)
    held_by_seed, held_digests, training_digests = {}, set(), set()
    robot = RobotModel(robot_version=ROBOT_809)
    detector = cv2.aruco.CharucoDetector(_board())
    cells, totals = [], {arm: Counter() for arm in arms}
    shared_commands, training_images, held_images, valid_holdouts = 0, 0, 0, 0
    for scene in scenes:
        saved = read(trial / scene / "truth.json")
        truth, board = [rigid_pose(saved[k]) for k in ("T_gripper_camera", "T_base_board")]
        for pose, expected in zip((truth, board), fixture_poses(scene), strict=True):
            np.testing.assert_allclose(pose, expected, atol=1e-8, rtol=0)
        for seed in seeds:
            directory = trial / scene / f"seed_{seed}"
            holdout = check_holdout(directory / "holdout", robot)
            if held_by_seed.setdefault(seed, holdout[3]) != holdout[3]:
                raise ValueError(f"Different reserved view commands across scenes for seed {seed}")
            md = read(directory / "holdout/manifest.json")
            held_digests.update(row["rgb_sha256"] for row in md["views"])
            held_images += len(holdout[0])
            valid_holdouts += len(holdout[2])
            frame_dir = directory / "frames"
            pool = {v.id: v for v in build_pool(robot, seed)}

            @lru_cache(maxsize=None)
            def load(key):
                frame = training_frame(frame_dir, key, robot, holdout[3], truth, board)
                metadata = read(frame_dir / (key + ".json"))
                training_digests.add(metadata["rgb_sha256"])
                camera_board = np.linalg.solve(np.asarray(metadata["T_measured"]) @ truth, board)
                measured_marks = marker_observations(frame_dir, key, camera_board, detector)
                if frame[1] != measured_marks["detected_corners"]:
                    raise ValueError(f"Different detector outputs for {key}")
                return frame, measured_marks, metadata["q"]

            arm_frames, prefixes = [], []
            for arm in arms:
                path = directory / arm / "run.json"
                run = read(path)
                if run["arm"] != arm:
                    raise ValueError(f"Wrong arm in {path}")
                cell = check_cell(path, scene, seed, protocol["method"], "off", holdout,
                                  lambda key: load(key)[0], truth)
                cell.pop("condition")
                cell["arm"] = arm
                counts, bootstrap = Counter(), []
                image_checkpoints = {}
                frames = {r["frame"] for r in run["rows"]}
                for row in run["rows"]:
                    _, marks, q = load(row["frame"])
                    counts.update(marks)
                    counts["attempts"] += 1
                    counts["pnp_successes"] += row["success"]
                    decision = row["decision"]
                    active = decision["selection_phase"] == "information_gain"
                    expected_marker = arm == "marker" and active
                    for k in ("marker_support_mean", "marker_weight_spread"):
                        if (k in decision) != expected_marker or (k in decision and not 0 <= decision[k] <= 1):
                            raise ValueError(f"Wrong treatment flags in {path} at shot {row['attempt']}")
                    if active:
                        anneal = decision["annealing"]
                        if anneal["steps"] != protocol["annealing_steps"] or anneal["cooling"] != protocol["cooling"]:
                            raise ValueError(f"Incorrect annealing parameters in {path}")
                        if anneal["seed_components"] != [seed, row["attempt"], 5107]:
                            raise ValueError(f"Unexpected annealing proposal seed in {path}")
                        counts["active_shots"] += 1
                    else:
                        bootstrap.append(row["frame"])
                    if row["attempt"] in CHECKPOINTS:
                        image_checkpoints[row["attempt"]] = summarize(counts)
                    if row["view_id"] in pool:
                        np.testing.assert_allclose(pool[row["view_id"]].q, q, atol=1e-10, rtol=0)
                    elif not (active and anneal["winner"] == "continuous" and row["view_id"] == 200000 + row["attempt"]):
                        raise ValueError(f"Unregistered command in {path} at shot {row['attempt']}")
                cell["acquired_images"] = summarize(counts)
                cell["image_checkpoints"] = image_checkpoints
                cells.append(cell)
                totals[arm].update(counts)
                arm_frames.append(frames)
                prefixes.append(bootstrap)
            if prefixes[0] != prefixes[1]:
                raise ValueError(f"Bootstrap frames differ for {scene}/{seed}")
            shared_commands += len(set.intersection(*arm_frames))
            training_images += len(set.union(*arm_frames))
            load.cache_clear()
    checks = [point for cell in cells for point in cell["checkpoints"]]
    maxima = {k: max((c["absolute_differences"][k] for c in checks if c["absolute_differences"][k] is not None),
                     default=None) for k in METRICS}
    overlap = dict(training_vs_holdout=len(training_digests & held_digests),
                   fitting_vs_training=len(historical & training_digests), fitting_vs_holdout=len(historical & held_digests))
    return dict(acquisition_opencv=protocol["opencv"], verification_opencv=cv2.__version__, cells_checked=len(cells),
                checkpoints_checked=len(checks), total_attempts=sum(c["attempts"] for c in totals.values()),
                independent_holdout_captures=held_images, valid_holdout_captures=valid_holdouts,
                shared_commands=shared_commands, training_captures=training_images, historical_images=len(historical),
                image_digest_overlap=overlap, observed={arm: summarize(totals[arm]) for arm in arms},
                metric_tolerances=dict(zip(METRICS, TOLERANCE)), max_absolute_metric_differences=maxima,
                all_checked_match=not any(overlap.values()) and all(c["matched"] for c in cells), cells=cells)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    result = verify(args.trial)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "cells"}, indent=2))
    if not result["all_checked_match"]:
        raise SystemExit(1)
