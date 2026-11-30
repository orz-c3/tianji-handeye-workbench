"""Recompute both closed-loop estimates and both fits on each trajectory's saved RGB frames."""
import argparse
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.stats import spearmanr

from experiments.board_factorial.analyze import stats
from experiments.board_factorial.generalization_scene import fixture_poses
from experiments.board_factorial.generalization_verify import (
    CHECKPOINTS, check_cell, check_holdout, reconstruct, rigid_pose, training_frame,
)
from experiments.board_factorial.pool import build_pool
from experiments.board_factorial.quality import MODEL as FRAME_MODEL
from experiments.board_factorial.run import read, rgb, write
from experiments.board_factorial.verify import METRICS, ROOT
from handeye.kinematics import RobotModel
from experiments.robot_809 import ROBOT_809
from handeye.policies import project
from handeye.vision import K, cv2
from .model import MODEL, corner_weights
from .run import ARMS, METHOD, SCENARIOS, SEEDS


def historical_images(protocol):
    """Hash every eligible image regardless of its marker/ChArUco detection status."""
    for filename, digest in protocol["code"].items():
        if sha256((ROOT / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen input changed since acquisition: {filename}")
    hashes, eligible = set(), set()
    for source in (FRAME_MODEL, MODEL):
        model = read(source)
        used = set(model["training_seeds"]) | set(model["validation_seeds"])
        if used.intersection(protocol["seeds"]):
            raise ValueError(f"Model and test seeds overlap in {source}")
        eligible.update((collection, seed) for collection in model["sources"] for seed in used)
    for collection in {name for name, _ in eligible}:
        manifests = list((ROOT / collection).glob("seed_*/manifest.json"))
        if not manifests:
            raise FileNotFoundError(collection)
        for path in manifests:
            manifest = read(path)
            if (collection, manifest["seed"]) not in eligible:
                continue
            for item in manifest["views"]:
                if "image" in item and item["id"] not in manifest["holdout_ids"]:
                    hashes.add(sha256((path.parent / item["image"]).read_bytes()).hexdigest())
    expected_count = sum(v["images"] for v in read(MODEL)["all_image_counts_by_seed"].values())
    if len(hashes) != expected_count:
        raise ValueError("Number of available historical images differs from the frozen fit")
    return hashes


def weight_diagnostics(weights, error_squared):
    """Descriptive association only, evaluated on unique PnP-usable training views."""
    x, y = np.concatenate(weights), np.concatenate(error_squared)
    groups = np.array_split(np.argsort(x), 4)
    quartiles = [dict(corners=len(g), mean_weight=float(x[g].mean()),
                      min_weight=float(x[g].min()), max_weight=float(x[g].max()),
                      localization_rms_px=float(np.sqrt(y[g].mean()))) for g in groups]
    rho = float(spearmanr(x, y).statistic) if np.ptp(x) > 0 and np.ptp(y) > 0 else None
    return dict(unique_corners=len(x), neutral_weights=int((x == 1).sum()), quartiles=quartiles,
                spearman_weight_vs_squared_error=rho)


def verify_arm(directory, arm, scene, seed, holdout, truth, load_frame, pool):
    path = directory / arm / "run.json"
    run = read(path)
    if run["arm"] != arm:
        raise ValueError(f"Incorrect arm recorded in {path}")
    weighted = arm == "marker"

    def actual_frame(key):
        raw, processed, _, _ = load_frame(key)
        return processed if weighted else raw

    cell = check_cell(path, scene, seed, METHOD, "off", holdout, actual_frame, truth)
    cell["arm"] = arm
    selected, bootstrap = [], []
    refit = []
    other_obs = []
    held = list(holdout[2].values())
    counts = Counter()
    for row in run["rows"]:
        raw, processed, command, diagnostics = load_frame(row["frame"])
        obs = processed[0]
        selection = row["decision"]
        payload = row.get("post_capture_quality")
        if (payload is not None) != (weighted and obs is not None):
            raise ValueError(f"Unexpected post-acquisition weights at {path}, shot {row['attempt']}")
        if payload is not None:
            np.testing.assert_array_equal(payload["corner_ids"], obs.corner_ids)
            np.testing.assert_allclose(payload["weights"], obs.corner_weights, rtol=1e-6, atol=1e-7)
            if payload["diagnostics"] != diagnostics:
                raise ValueError(f"Marker pixel diagnostics differ in {path} at shot {row['attempt']}")
            counts.update(diagnostics)
            counts["weighted_observations"] += 1
            counts["weighted_corners"] += len(obs.corner_ids)
        if any(k in selection for k in ("marker_support_mean", "marker_weight_spread", "post_capture_quality")):
            raise ValueError(f"Image-quality measurements found among pre-shot candidate scores at {path}")
        if selection["selection_phase"] == "information_gain":
            anneal = selection["annealing"]
            if (anneal["seed_components"] != [seed, row["attempt"], 5107] or
                    anneal["steps"] != 32 or anneal["cooling"] != .90):
                raise ValueError(f"Incorrect annealing parameters at {path}")
            if row["view_id"] not in pool and (
                    anneal["winner"] != "continuous" or row["view_id"] != 200000 + row["attempt"]):
                raise ValueError(f"Unexpected continuous pose at {path}")
        else:
            if row["view_id"] not in pool:
                raise ValueError(f"Bootstrap view missing from pool at {path}")
            bootstrap.append(row["frame"])
        if row["view_id"] in pool:
            np.testing.assert_allclose(command, pool[row["view_id"]].q, atol=1e-10, rtol=0)
        if obs is not None:
            other_obs.append(raw[0] if weighted else obs)
        selected.append(row["frame"])
        if row["attempt"] in CHECKPOINTS:
            other = dict(zip(METRICS, reconstruct(other_obs, held, truth)))
            actual = cell["checkpoints"][len(refit)]["reconstructed"]
            unweighted_fit, weighted_fit = (other, actual) if weighted else (actual, other)
            delta = {k: (weighted_fit[k] - unweighted_fit[k]
                         if unweighted_fit[k] is not None and weighted_fit[k] is not None else None) for k in METRICS}
            refit.append(dict(shots=row["attempt"], unweighted=unweighted_fit, weighted=weighted_fit, delta=delta))
    cell.update(treatment_counts=dict(counts), same_sequence_refits=refit)
    return cell, set(selected), bootstrap


def fixed_sequence_summary(cells, seeds, scenes):
    by_group = {(c["arm"], c["scene"], c["seed"], r["shots"]): r for c in cells for r in c["same_sequence_refits"]}
    result = {}
    for arm in ARMS:
        result[arm] = {}
        for b in CHECKPOINTS:
            at_budget = {}
            for metric in METRICS:
                contrasts = {}
                for seed in seeds:
                    values = [by_group[arm, scene, seed, b]["delta"][metric] for scene in scenes]
                    contrasts[seed] = fmean(values) if None not in values else None
                at_budget[metric] = stats(contrasts)
            result[arm][b] = at_budget
    return result


def verify(trial):
    protocol = read(trial / "protocol.json")
    scenes, seeds = protocol["scenarios"], protocol["seeds"]
    if (tuple(scenes) != tuple(SCENARIOS) or tuple(seeds) != tuple(SEEDS) or
            tuple(protocol["arms"]) != tuple(ARMS) or tuple(protocol["checkpoints"]) != CHECKPOINTS or
            protocol["method"] != METHOD or protocol["full_board"] or protocol["budget"] != 48):
        raise ValueError("Unexpected post-capture experiment protocol")
    historical = historical_images(protocol)
    training, held_hashes = set(), set()
    held_by_seed = {}
    samples, weights, errors = [], [], []
    counts = Counter()
    robot = RobotModel(robot_version=ROBOT_809)
    for scene in scenes:
        records = read(trial / scene / "truth.json")
        truth, board = [rigid_pose(records[k]) for k in ("T_gripper_camera", "T_base_board")]
        for actual, expected in zip((truth, board), fixture_poses(scene), strict=True):
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)
        for seed in seeds:
            group = trial / scene / f"seed_{seed}"
            holdout = check_holdout(group / "holdout", robot)
            if held_by_seed.setdefault(seed, holdout[3]) != holdout[3]:
                raise ValueError(f"Holdout commands changed across scenes for seed {seed}")
            held_hashes.update(v["rgb_sha256"] for v in read(group / "holdout/manifest.json")["views"])
            counts["heldout_frames"] += len(holdout[0])
            counts["usable_heldout_frames"] += len(holdout[2])
            pool = {v.id: v for v in build_pool(robot, seed)}
            frame_dir = group / "frames"

            @lru_cache(maxsize=None)
            def load(key):
                frame = training_frame(frame_dir, key, robot, holdout[3], truth, board)
                obs, *meta = frame
                record = read(frame_dir / (key + ".json"))
                training.add(record["rgb_sha256"])
                adjusted, diagnostics = obs, None
                if obs is not None:
                    w, diagnostics = corner_weights(rgb(frame_dir / (key + ".png")), obs.corner_ids)
                    if w.shape != obs.corner_ids.shape or not np.isfinite(w).all() or np.any(w <= 0):
                        raise ValueError(f"Invalid reconstructed weights for {key}")
                    adjusted = replace(obs, corner_weights=w)
                    uv, _ = project(obs.view.T_base_gripper, truth, board, obs.object_points)
                    weights.append(w)
                    errors.append(np.square(uv - obs.image_points).sum(axis=1))
                return frame, (adjusted, *meta), record["q"], diagnostics

            prefixes, sequences = [], []
            for arm in ARMS:
                checked, selected, prefix = verify_arm(group, arm, scene, seed, holdout, truth, load, pool)
                samples.append(checked)
                sequences.append(selected)
                prefixes.append(prefix)
            if prefixes[0] != prefixes[1]:
                raise ValueError(f"Different bootstrap observation sequences in {group}")
            counts["shared_commands"] += len(set.intersection(*sequences))
            counts["training_frames"] += len(set.union(*sequences))
            load.cache_clear()
    checks = [c for run in samples for c in run["checkpoints"]]
    max_error = {m: max((c["absolute_differences"][m] for c in checks if c["absolute_differences"][m] is not None),
                        default=None) for m in METRICS}
    overlaps = dict(historical_training=len(historical & training), historical_holdout=len(historical & held_hashes),
                    training_holdout=len(training & held_hashes))
    return dict(opencv=cv2.__version__, cells_checked=len(samples), checkpoints_checked=len(checks),
                attempts=len(samples) * protocol["budget"], **counts, distinct_historical_images=len(historical),
                image_hash_overlap=overlaps, max_metric_difference=max_error, weight_diagnostics=weight_diagnostics(weights, errors),
                fixed_sequence_weighted_minus_unweighted=fixed_sequence_summary(samples, seeds, scenes),
                all_checked_match=not any(overlaps.values()) and all(r["matched"] for r in samples), cells=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.trial)
    write(args.output, result)
    print({key: result[key] for key in ("cells_checked", "checkpoints_checked", "all_checked_match")})
    if not result["all_checked_match"]:
        raise SystemExit(1)
