"""Recreate stress-test RGBs, rerun detections and audit the paired calibration endpoints."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from experiments.board_factorial.generalization_scene import fixture_poses
from experiments.board_factorial.generalization_verify import CHECKPOINTS, check_holdout, training_frame
from experiments.board_factorial.pool import build_pool
from experiments.board_factorial.run import read, rgb, write
from experiments.board_factorial.verify import METRICS, TOLERANCE
from experiments.marker_image_quality.model import corner_weights
from experiments.marker_image_quality.verify import historical_images, weight_diagnostics
from handeye.crv_board_pose import refine
from handeye.experiment import fit, reprojection_rmse
from handeye.kinematics import RobotModel
from experiments.robot_809 import ROBOT_809
from handeye.policies import project
from handeye.vision import K, pose_error
from .conditions import CONDITIONS, degrade


def require(condition, context):
    if not condition:
        raise ValueError(context)


def regenerate(raw_root, derived_root, image, original, record, truth, board, condition, seed):
    path = raw_root / image
    digest = sha256(path.read_bytes()).hexdigest()
    require(original["rgb_sha256"] == record["raw_sha256"] == digest, f"Raw image fingerprint {path}")
    np.testing.assert_array_equal(record["q"], original["q"])
    np.testing.assert_array_equal(record["T_measured"], original["T_measured"])
    derived = derived_root / image
    require(sha256(derived.read_bytes()).hexdigest() == record["rgb_sha256"], f"Derived image fingerprint {derived}")
    camera_board = np.linalg.solve(np.asarray(original["T_measured"]) @ truth, board)
    np.testing.assert_array_equal(degrade(rgb(path), camera_board, condition, seed), rgb(derived),
                                  err_msg=f"Regenerating {derived}")
    return digest


def reconstruct(observations, held, clean_held, truth):
    for end in range(len(observations), 2, -1):
        prefix = observations[:end]
        try:
            X, Y = fit(prefix)
            X, Y = refine(prefix, X, Y, K)
        except ValueError:
            continue
        return (*pose_error(X, truth), reprojection_rmse(held, X, Y), reprojection_rmse(clean_held, X, Y))
    return (None,) * 4


def verify_arm(path, arm, condition, seed, fixture, holdout, clean_usable, truth, pool, load):
    run = read(path)
    ids, digest, usable, _, _ = holdout
    rows = run["rows"]
    require(run["seed"] == seed and run["condition"] == condition and run["fixture"] == fixture and
            run["arm"] == arm and run["method"] == "crv_board_pose_quality_anneal" and not run["full_board"],
            f"Unexpected configuration {path}")
    require(sorted(run["usable_holdout_ids"]) == sorted(usable) and sorted(run["heldout_ids"]) == ids and
            run["holdout_sha256"] == digest and sorted(run["usable_clean_holdout_ids"]) == sorted(clean_usable),
            f"Wrong holdout frames {path}")
    require([r["attempt"] for r in rows] == list(range(1, len(rows) + 1)) and len(rows) <= 48 and
            bool(run["completed"]) == (len(rows) == 48) and bool(run["stop_reason"]) != bool(run["completed"]),
            f"Incomplete trajectory without recorded reason {path}")
    acquired, keys, bootstrap, checks = [], [], [], []
    frequencies = Counter()
    for row in rows:
        key, decision = row["frame"], row["decision"]
        observation, adjusted, q, n, margin, diagnostics = load(key)
        use_weights = arm == "marker" and observation is not None
        require(row["success"] == (observation is not None) and row["corner_count"] == n and
                abs(row["actual_margin_px"] - margin) < 1e-6, f"Unexpected observation {path} {key}")
        saved = row.get("post_capture_quality")
        require((saved is not None) == use_weights, f"Unexpected treatment {path} {key}")
        if use_weights:
            np.testing.assert_array_equal(saved["corner_ids"], adjusted.corner_ids)
            np.testing.assert_allclose(saved["weights"], adjusted.corner_weights, rtol=1e-6, atol=1e-7)
            require(saved["diagnostics"] == diagnostics, f"Measured code payload {path} {key}")
        if observation is not None:
            acquired.append(adjusted if use_weights else observation)
            frequencies.update(diagnostics)
            frequencies["valid_observations"] += 1
        if "annealing" in decision:
            audit = decision["annealing"]
            require(audit["steps"] == 32 and audit["cooling"] == .90 and
                    audit["seed_components"] == [seed, row["attempt"], 5107], f"Anneal mismatch {key}")
        else:
            require("bootstrap" in decision["selection_phase"], f"Unexpected active action at {key}")
            bootstrap.append(key)
        require("post_capture_quality" not in decision and "marker_support_mean" not in decision,
                f"Unexpected pre-acquisition feature {key}")
        if row["view_id"] in pool:
            np.testing.assert_allclose(pool[row["view_id"]].q, q, rtol=0., atol=1e-10)
        else:
            require(decision["annealing"]["winner"] == "continuous" and row["view_id"] == 200000 + row["attempt"],
                    f"Unexpected new view {key}")
        keys.append(key)
        frequencies["attempted"] += 1
        if row["attempt"] in CHECKPOINTS:
            estimates = reconstruct(acquired, list(usable.values()), list(clean_usable.values()), truth)
            differences = {}
            for name, value, tol in zip((*METRICS, "clean_heldout_rmse_px"), estimates,
                                        (*TOLERANCE, TOLERANCE[-1]), strict=True):
                recorded = row[name]
                require((value is None) == (recorded is None), f"Estimate availability {path} {key} {name}")
                if value is not None:
                    differences[name] = abs(value - recorded)
                    require(differences[name] <= tol, f"Estimate mismatch {path} {key} {name}: {differences[name]}")
            checks.append(dict(shots=row["attempt"], delta=differences))
    require(len(keys) == len(set(keys)), f"Repeated command {path}")
    return dict(completed=run["completed"], stop_reason=run["stop_reason"], measurements=dict(frequencies),
                checks=checks), keys, bootstrap


def verify(trial, wait_seconds=0):
    protocol = read(trial / "protocol.json")
    seeds = protocol["seeds"]
    require(tuple(protocol["conditions"]) == CONDITIONS, "Missing condition")
    history = historical_images(protocol)
    robot = RobotModel(robot_version=ROBOT_809)
    raw_train, raw_test, processed_train, processed_test = set(), set(), set(), set()
    tallies = {c: (Counter(), defaultdict(Counter), [], []) for c in CONDITIONS}
    summary, paired_cells = {}, []
    for seed in seeds:
        raw_root = trial / "raw" / f"seed_{seed}"
        pool = {v.id: v for v in build_pool(robot, seed)}
        clean_usable = None
        for condition in CONDITIONS:
            group = trial / condition / f"seed_{seed}"
            if wait_seconds:
                deadline = monotonic() + wait_seconds
                while not all((group / arm / "run.json").exists() for arm in ("baseline", "marker")):
                    if monotonic() > deadline:
                        raise TimeoutError(f"Waiting for paired trajectories in {group}")
                    sleep(3)
            counts, by_arm, weights, errors = tallies[condition]
            fixture = protocol["seed_fixture"][str(seed)]
            geometry = read(trial / "fixtures" / fixture / "truth.json")
            truth, board = [np.asarray(geometry[k]) for k in ("T_gripper_camera", "T_base_board")]
            for a, b in zip((truth, board), fixture_poses(fixture), strict=True):
                np.testing.assert_allclose(a, b, rtol=0., atol=1e-8)
            test = check_holdout(group / "holdout", robot)
            if clean_usable is None:
                clean_usable = check_holdout(raw_root / "holdout", robot)[2]
            original_test = read(raw_root / "holdout/manifest.json")["views"]
            for original, rec in zip(original_test, read(group / "holdout/manifest.json")["views"], strict=True):
                require(original["id"] == rec["id"] and original["image"] == rec["image"], "Holdout command")
                raw_test.add(regenerate(raw_root / "holdout", group / "holdout", rec["image"], original,
                                        rec, truth, board, condition, seed))
                processed_test.add(rec["rgb_sha256"])
            counts["holdouts"] += len(test[0])
            counts["usable_holdouts"] += len(test[2])

            @lru_cache(maxsize=None)
            def load(key):
                frames = group / "frames"
                original = read(raw_root / "frames" / (key + ".json"))
                record = read(frames / (key + ".json"))
                raw_train.add(regenerate(raw_root / "frames", frames, key + ".png", original, record,
                                         truth, board, condition, seed))
                processed_train.add(record["rgb_sha256"])
                obs, n, _, margin = training_frame(frames, key, robot, test[3], truth, board)
                weighted, diagnostics = None, None
                if obs is not None:
                    w, diagnostics = corner_weights(rgb(frames / (key + ".png")), obs.corner_ids)
                    require(np.isfinite(w).all() and (w > 0).all(), f"Invalid weights for {key}")
                    weighted = replace(obs, corner_weights=w)
                    uv, _ = project(obs.view.T_base_gripper, truth, board, obs.object_points)
                    weights.append(w)
                    errors.append(np.square(uv - obs.image_points).sum(axis=1))
                return obs, weighted, record["q"], n, margin, diagnostics

            sequences, prefixes, arms = {}, {}, {}
            for arm in ("baseline", "marker"):
                cell, keys, prefix = verify_arm(group / arm / "run.json", arm, condition, seed, fixture,
                                                 test, clean_usable, truth, pool, load)
                by_arm[arm].update(cell["measurements"])
                sequences[arm], prefixes[arm], arms[arm] = keys, prefix, cell
            require(prefixes["baseline"] == prefixes["marker"], f"Initialization mismatch {group}")
            a, b = sequences["baseline"], sequences["marker"]
            counts["unique_training_views"] += len(set(a) | set(b))
            counts["shared_commands"] += len(set(a) & set(b))
            same = sum(i == j for i, j in zip(a, b))
            counts["paired_shots"] += min(len(a), len(b))
            counts["identical_paired_shots"] += same
            paired_cells.append(dict(condition=condition, seed=seed, fixture=fixture,
                                     identical_paired_shots=same, arms=arms))
            load.cache_clear()
        print(f"Verified seed {seed} in {len(CONDITIONS)} conditions", flush=True)
    for condition, (counts, by_arm, weights, errors) in tallies.items():
        summary[condition] = dict(**counts, measurements={arm: dict(c) for arm, c in by_arm.items()},
                                  weight_error_nominal_corner=weight_diagnostics(weights, errors) if weights else None)
    overlaps = dict(historical_vs_raw_training=len(history & raw_train), historical_vs_raw_holdout=len(history & raw_test),
                    raw_training_vs_holdout=len(raw_train & raw_test),
                    processed_training_vs_holdout=len(processed_train & processed_test))
    require(not any(overlaps.values()), f"Image overlap: {overlaps}")
    checks = [c for cell in paired_cells for arm in cell["arms"].values() for c in arm["checks"]]
    maxima = {m: max((c["delta"][m] for c in checks if m in c["delta"]), default=None)
              for m in (*METRICS, "clean_heldout_rmse_px")}
    return dict(all_checked_match=True, trajectories=len(paired_cells)*2, checkpoints_checked=len(checks),
                primary_checkpoints_with_estimate=sum(c["shots"] == 48 and "translation_mm" in c["delta"] for c in checks),
                max_endpoint_difference=maxima, historical_unique_images=len(history), image_hash_overlap=overlaps,
                raw_unique_training_images=len(raw_train), raw_unique_holdouts=len(raw_test),
                condition_results=summary, paired_cells=paired_cells)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--wait-seconds", type=int, default=0, help="Wait up to this many seconds for each pending pair")
    args = cli.parse_args()
    out = verify(args.trial, args.wait_seconds)
    write(args.output, out)
    print(out["trajectories"], out["checkpoints_checked"], out["max_endpoint_difference"])
