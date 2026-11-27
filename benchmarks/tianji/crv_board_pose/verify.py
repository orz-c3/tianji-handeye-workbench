"""Compare saved CRV and random trajectories under identical board-pose solvers."""
import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from handeye.crv_board_pose import refine
from handeye.experiment import fit, measure, reprojection_rmse
from handeye.policies import Candidate, Observation
from handeye.vision import BOARD_CENTER_ID, K, cv2, pose_error

METHODS = ("crv_board_pose", "random")
METRICS = ("translation_mm", "rotation_deg", "heldout_rmse_px")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def candidate(row):
    return Candidate(row["id"], np.asarray(row["q"]), np.asarray(row.get("T_measured", row["T_base_gripper"])))


def heldout_observations(folder, manifest):
    rows = {r["id"]: r for r in manifest["views"]}
    obs = []
    for view_id in manifest["holdout_ids"]:
        row = rows[view_id]
        if row["role"] != "holdout":
            raise ValueError(f"Unexpected holdout role for {view_id}")
        raw = np.fromfile(folder / row["image"], np.uint8)
        rgb = cv2.cvtColor(cv2.imdecode(raw, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        try:
            obs.append(measure(candidate(row), rgb))
        except ValueError:
            continue
    return obs


def from_measurement(row):
    return Observation(candidate(row), np.asarray(row["T_camera_board"]), np.asarray(row["object_points"]),
                       np.asarray(row["image_points"]), np.asarray(row["corner_ids"]), None)


def evaluate(X, Y, truth, test):
    t, r = pose_error(X, truth)
    return dict(zip(METRICS, (t, r, reprojection_rmse(test, X, Y))))


def inspect_run(folder, method, manifest, test, truth, counts):
    summary = load(folder / "summary.json")
    actions = load(folder / "actions.json")
    ids = [a["id"] for a in actions]
    train = {r["id"] for r in manifest["views"] if r.get("role") == "arm"}
    if not set(ids) <= train or len(set(ids)) != len(ids) or set(ids).intersection(manifest["holdout_ids"]):
        raise ValueError(f"Repeated or non-training acquisition in {folder}")
    if (summary["method"] != method or summary["heldout_ids"] != manifest["holdout_ids"] or
            {o.view.id for o in test} != set(summary["heldout_ids"]) - {f["id"] for f in summary["heldout_failures"]}):
        raise ValueError(f"Method or evaluated holdout set differs in {folder}")
    with (folder / "curve.csv").open(encoding="utf-8-sig", newline="") as stream:
        curve = list(csv.DictReader(stream))
    measured = [from_measurement(row) for row in load(folder / "measurements.json")]
    if ([int(row["view_id"]) for row in curve] != ids or
            [o.view.id for o in measured] != [int(row["view_id"]) for row in curve if row["success"] == "True"]):
        raise ValueError(f"Inconsistent measurements and actions in {folder}")
    results = {}
    for count in counts:
        included = set(ids[:count])
        obs = [o for o in measured if o.view.id in included]
        X, Y = fit(obs)
        park = evaluate(X, Y, truth, test)
        X, Y = refine(obs, X, Y, K)
        refined = evaluate(X, Y, truth, test)
        expected = refined if method == "crv_board_pose" else park
        for ref in ([curve[count - 1], summary] if count == len(curve) else [curve[count - 1]]):
            for metric in METRICS:
                if not np.isclose(expected[metric], float(ref[metric]), atol=2e-6, rtol=1e-5):
                    raise ValueError(f"{folder.name}, shot {count}, {metric}: {expected[metric]} vs {ref[metric]}")
        R = np.stack([o.view.T_base_gripper[:3, :3] for o in obs])
        axes = Rotation.from_matrix(R[0].T @ R[1:]).as_rotvec()
        singular = np.rad2deg(np.linalg.svd(axes, compute_uv=False) / np.sqrt(len(axes)))
        results[count] = dict(park=park, refined=refined, valid=len(obs),
                              without_centre=sum(BOARD_CENTER_ID not in o.corner_ids for o in obs),
                              second_axis_rms_deg=float(singular[1]))
    return results


def verify(trial):
    config = load(trial / "run_config.json")
    if config["status"] != "completed" or config["backend"] != "replay" or not set(METHODS) <= set(config["methods"]):
        raise ValueError("Expected a completed paired Isaac replay with crv_board_pose and random.")
    counts = sorted({c for c in (12, 24, config["budget"]) if c <= config["budget"]})
    by_seed = {}
    for seed in config["seeds"]:
        root = Path(config["capture_root"])
        folder = root if (root / "manifest.json").is_file() else root / f"seed_{seed}"
        file = folder / "manifest.json"
        if sha256(file.read_bytes()).hexdigest() != config["manifests_sha256"][str(seed)]:
            raise ValueError(f"Capture manifest changed for {seed}")
        manifest = load(file)
        test = heldout_observations(folder, manifest)
        truth = np.asarray(load(folder / "truth.json")["T_gripper_camera"])
        if len(manifest["holdout_ids"]) != 6 or not test:
            raise ValueError(f"Missing holdout data for {seed}")
        results = {}
        for method in METHODS:
            run = trial / config["run_folders"][str(seed)][method]
            results[method] = inspect_run(run, method, manifest, test, truth, counts)
        by_seed[seed] = dict(usable_holdout_ids=[o.view.id for o in test], methods=results)
    aggregate = {}
    for count in counts:
        stats = {}
        for method in METHODS:
            runs = [seed["methods"][method][count] for seed in by_seed.values()]
            stats[method] = {solver: {k: float(np.mean([run[solver][k] for run in runs])) for k in METRICS}
                             for solver in ("park", "refined")}
            excitation = [run["second_axis_rms_deg"] for run in runs]
            stats[method].update(valid_sum=sum(run["valid"] for run in runs),
                                 without_centre_sum=sum(run["without_centre"] for run in runs),
                                 second_axis_rms_deg_range=[min(excitation), max(excitation)])
        stats["refined_crv_lower_seeds"] = {
            k: sum(seed["methods"][METHODS[0]][count]["refined"][k] < seed["methods"][METHODS[1]][count]["refined"][k]
                   for seed in by_seed.values()) for k in METRICS}
        aggregate[count] = stats
    return dict(trial=trial.name, seeds=config["seeds"], compared_solvers=["park", "refined"],
                training_holdout_disjoint=True, matching_recorded_metrics=True, by_seed=by_seed,
                aggregate=aggregate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = verify(args.trial)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["aggregate"], indent=2))
