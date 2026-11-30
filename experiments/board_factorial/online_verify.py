"""Independently check the cold-start gates, common stems, raw images and calibration endpoints."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from handeye.kinematics import RobotModel
from handeye.robot_versions import get_robot_version
from handeye.vision import cv2
from .generalization_scene import SCENARIOS, fixture_poses
from .generalization_verify import check_holdout, reconstruct
from .run import read, write
from .verify import METRICS, TOLERANCE, load_frame


TARGET_MM, TARGET_DEG = .05, .01


def require(condition, why):
    if not condition:
        raise ValueError(why)


def numeric_match(actual, expected, label):
    if expected is None:
        require(actual is None, label)
    else:
        require(actual is not None and np.isclose(actual, expected, rtol=0, atol=1e-12), label)


def check_gates(rows, rule):
    """Recompute each head's loss stream and gate from the saved pre-capture predictions."""
    names = ("p", "r")
    first = dict.fromkeys(names)
    history = {name: [] for name in names}
    labels = {name: [] for name in names}
    coverage = {name: set() for name in names}
    for shot, record in enumerate(rows, start=1):
        event = record["online"]
        require(event["attempt"] == record["attempt"] == shot
                and event["view_id"] == record["view_id"]
                and event["success"] == record["success"]
                and event["corners"] == record["corners"], f"Incorrect event identity at {shot}")
        require(event["active_before"] == {name: t is not None for name, t in first.items()},
                f"Incorrect pre-shot gates at {shot}")
        visible = event["visible_corners"]
        if event["features"] is not None:
            # The six-cell printed marker has three pixels per cell at the fixed 18 px split.
            require(event["size_bin"] == int(event["features"][1] >= np.log(18.)), f"Geometry bin at {shot}")
        for name in names:
            head = event[name]
            expected = float(record["success"]) if name == "p" else None
            if name == "r" and record["success"] and visible:
                expected = min(1., record["corners"] / visible)
            numeric_match(head["target"], expected, f"{name} target at {shot}")
            delta = None
            if expected is not None and head["prediction"] is not None and head["reference"] is not None:
                require(0 <= head["prediction"] <= 1 and 0 <= head["reference"] <= 1,
                        f"Prediction outside unit interval at {shot}")
                delta = (expected - head["reference"])**2 - (expected - head["prediction"])**2
                history[name].append(delta)
                labels[name].append(expected)
                coverage[name].add(event["size_bin"])
            numeric_match(head["delta"], delta, f"{name} per-image prediction advantage at {shot}")
            stream = history[name]
            n = len(stream)
            avg = sum(stream) / n if n else None
            recent = sum(stream[-4:]) / 4 if n >= 4 else None
            balance = name == "r" or 2 <= sum(labels[name]) <= n - 2
            both = coverage[name] == {0, 1}
            require((head["n_scored"], head["class_balance_ok"], head["both_size_bins"]) == (n, balance, both),
                    f"{name} scored sample counts at {shot}")
            numeric_match(head["mean_delta"], avg, f"{name} overall loss at {shot}")
            numeric_match(head["last4_delta"], recent, f"{name} recent loss at {shot}")
            gate = rule[name]
            if gate is not None and first[name] is None and delta is not None and balance and both:
                if (n >= gate["min_samples"] and (n - gate["min_samples"]) % gate.get("check_interval", 4) == 0
                        and avg > gate["margin"] and recent > 0):
                    first[name] = shot
        require(event["triggered_at"] == first and
                event["active_after"] == {name: t is not None for name, t in first.items()},
                f"Incorrect post-shot gates at {shot}")
    return first


def check_arm(path, run, base, common, held, get_frame, robot, truth):
    rows = run["rows"]
    scene, seed, backend, budget = common
    require((run["scene"], run["seed"], run["backend"], run["budget"]) == common
            and len(rows) == budget and len(set(r["frame"] for r in rows)) == budget, f"Run metadata at {path}")
    require(run["arm"] == path.parent.name and run["holdout_sha256"] == held[1]
            and sorted(run["usable_holdout_ids"]) == sorted(held[2]), f"Holdout metadata at {path}")
    is_base = run["arm"] == "baseline"
    require(run["method"] == ("crv_board_pose_anneal" if is_base else "crv_board_pose_online_quality_anneal"),
            f"Method differs at {path}")
    if is_base:
        require(run["rule"] == {"p": None, "r": None}, f"Baseline received quality feedback at {path}")
    trigger = check_gates(rows, run["rule"])
    earliest = min((t for t in trigger.values() if t is not None and t < budget), default=None)
    first_active = earliest + 1 if earliest is not None else None
    different = next((r["attempt"] for r, b in zip(rows, base["rows"], strict=True) if r["frame"] != b["frame"]), None)
    require((first_active, different) == (run["first_active_selection"], run["first_different_selection"])
            and (different is None or first_active is not None and different >= first_active),
            f"Branch timing at {path}")
    observations, endpoints = [], []
    primary = None
    last_values = (None, None, None)
    for row, stem in zip(rows, base["rows"], strict=True):
        shot, key = row["attempt"], row["frame"]
        q = np.asarray(row["q"], dtype="<f8")
        require(sha256(q.tobytes()).hexdigest()[:32] == key, f"Command and RGB key mismatch at {path}:{shot}")
        np.testing.assert_allclose(row["T_command"], robot.flange(q), atol=1e-8, rtol=0)
        if first_active is None or shot < first_active:
            require(row["decision"] == stem["decision"] and row["frame"] == stem["frame"]
                    and all(row["online"][h] == stem["online"][h] for h in ("p", "r")),
                    f"Common-stem observations or predictions at {path}:{shot}")
        obs, count, _ = get_frame(key)
        require(row["success"] == (obs is not None) and row["corners"] == (count if obs else 0),
                f"Raw detection mismatch at {path}:{shot}")
        if obs:
            observations.append(obs)
        checkpoint = shot in (12, 24, budget)
        if checkpoint or (obs and primary is None):
            last_values = reconstruct(observations, list(held[2].values()), truth)
        if (primary is None and last_values[0] is not None and last_values[0] <= TARGET_MM
                and last_values[1] <= TARGET_DEG):
            primary = shot
        if checkpoint:
            actual = last_values
            errors = {}
            for name, value, tolerance in zip(METRICS, actual, TOLERANCE, strict=True):
                saved = row[name]
                if value is None or saved is None:
                    require(value is saved is None, f"Solvability/visibility mismatch at {path}:{shot}")
                    errors[name] = None
                else:
                    errors[name] = abs(saved - value)
                    require(errors[name] <= tolerance, f"{name} difference {errors[name]} at {path}:{shot}")
            endpoints.append(dict(shot=shot, error=errors, recomputed=dict(zip(METRICS, actual))))
    logged_primary = next((row["attempt"] for row in rows if row["translation_mm"] is not None
                           and row["translation_mm"] <= TARGET_MM and row["rotation_deg"] <= TARGET_DEG), None)
    require(primary == logged_primary, f"Raw time-to-target differs at {path}: {primary} vs {logged_primary}")
    return dict(scene=scene, seed=seed, arm=run["arm"], file_sha256=sha256(path.read_bytes()).hexdigest(),
                first_target=primary, capped_time_to_target=budget + 1 if primary is None else primary,
                trigger=trigger, first_different_selection=different, checkpoints=endpoints)


def verify(trial, scenes, seeds, arms):
    config = read(trial / "online_protocol.json")
    model = get_robot_version(config.get("robot_version", "809"))
    require(config["urdf_sha256"] == model.urdf_sha256 and
            ("model_id" not in config or model.matches(config)), "Robot identity differs from the trial")
    robot = RobotModel(robot_version=model)
    budget = config["budget"]
    totals = dict(attempts=0, unique_training_frames=0, holdout_frames=0, checkpoints=0)
    details = []
    for scene in scenes:
        metadata = read(trial / scene / "truth.json")
        truth, board = fixture_poses(scene)
        np.testing.assert_allclose(truth, metadata["T_gripper_camera"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(board, metadata["T_base_board"], atol=1e-8, rtol=0)
        truth = np.array(metadata["T_gripper_camera"])
        for seed in seeds:
            directory = trial / scene / f"seed_{seed}"
            held = check_holdout(directory / "holdout", robot)
            base = read(directory / "baseline" / "run.json")
            cache = {}

            def frame(key):
                if key not in cache:
                    cache[key] = load_frame(directory / "frames", key, robot, held[3])
                return cache[key]

            for arm in arms:
                path = directory / arm / "run.json"
                run = read(path)
                if "robot_version" in config:
                    require(model.matches(run), f"Robot identity differs at {path}")
                result = check_arm(path, run, base, (scene, seed, config["backend"], budget),
                                   held, frame, robot, truth)
                details.append(result)
                totals["attempts"] += budget
                totals["checkpoints"] += len(result["checkpoints"])
            totals["unique_training_frames"] += len(cache)
            totals["holdout_frames"] += len(held[0])
    maximum = {name: max((cp["error"][name] for arm in details for cp in arm["checkpoints"]
                          if cp["error"][name] is not None), default=None) for name in METRICS}
    return dict(verified=True, **model.metadata(), backend=config["backend"], budget=budget, scenes=list(scenes), seeds=list(seeds),
                arms=list(arms), completed_trajectories=len(details), opencv=cv2.__version__, **totals,
                target=dict(translation_mm=TARGET_MM, rotation_deg=TARGET_DEG),
                max_reconstruction_difference=maximum, cells=details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", choices=SCENARIOS, nargs="+", default=SCENARIOS)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    args = parser.parse_args()
    result = verify(args.trial, args.scenes, args.seeds, args.arms)
    write(args.output, result)
    print({k: v for k, v in result.items() if k != "cells"}, flush=True)
