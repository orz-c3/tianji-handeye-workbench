"""Fixed-trajectory solver ablation with 3-pixel motion blur on every fourth shot."""
import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import t

from experiments.board_factorial.generalization import heldout_frames
from experiments.board_factorial.run import ROOT, fingerprint, read, rgb, write
from experiments.marker_image_quality.model import MODEL, corner_weights
from handeye.crv_board_pose import refine
from handeye.experiment import fit, measure, reprojection_rmse
from handeye.kinematics import RobotModel
from experiments.robot_809 import ROBOT_809
from handeye.policies import Candidate
from handeye.vision import K, cv2, pose_error
from .conditions import _fixture
from .run import DEFAULT_OUTPUT, SEEDS


REPORT = ROOT / "benchmarks/tianji/marker_quality_stress/intermittent.json"
CHECKPOINTS = (12, 24, 48)


def compare_seed(trial, seed, robot):
    source = trial / "clean" / f"seed_{seed}"
    trajectory = read(source / "baseline/run.json")
    if not trajectory["completed"] or len(trajectory["rows"]) != 48:
        raise ValueError(f"Incomplete clean trajectory for seed {seed}")
    fixture = trajectory["fixture"]
    truth = np.asarray(read(trial / "fixtures" / fixture / "truth.json")["T_gripper_camera"])
    _, test, test_digest = heldout_frames(None, robot, seed, source / "holdout")
    kernel_3px = _fixture(seed)[2][1]
    baseline, marker, frames, checkpoints = [], [], [], {}
    for attempt, row in enumerate(trajectory["rows"], 1):
        if row["attempt"] != attempt:
            raise ValueError(f"Unexpected attempt order for seed {seed}")
        path = source / "frames" / row["frame"]
        record = read(path.with_suffix(".json"))
        image_path = path.with_suffix(".png")
        if not record["raw_sha256"] == record["rgb_sha256"] == fingerprint(image_path):
            raise ValueError(f"Clean input fingerprint mismatch for {image_path}")
        image = rgb(image_path)
        blurred = attempt % 4 == 0
        if blurred:
            image = cv2.filter2D(image, -1, kernel_3px)
        frame = dict(attempt=attempt, frame=row["frame"], blurred=blurred, corners=0,
                     clean_accepted=row["success"], pixels_sha256=sha256(image.tobytes()).hexdigest())
        view = Candidate(row["view_id"], np.asarray(record["q"]), np.asarray(record["T_measured"]))
        try:
            obs = measure(view, image)
        except ValueError as exc:
            frame["rejection"] = str(exc)
        else:
            weights, _ = corner_weights(image, obs.corner_ids)
            if (weights.shape != obs.corner_ids.shape or not np.isfinite(weights).all()
                    or np.any(weights <= 0)):
                raise ValueError("Unusable predicted corner weights")
            baseline.append(obs)
            marker.append(replace(obs, corner_weights=weights))
            frame.update(corners=len(obs.corner_ids), mean_weight=float(np.mean(weights)))
        frames.append(frame)
        if attempt in CHECKPOINTS:
            # fit() uses the common PnP poses. Both refinements start at exactly the same transforms.
            original = fit(baseline) if len(baseline) >= 3 else None
            values = {}
            for name, observed in (("baseline", baseline), ("marker", marker)):
                if original is None:
                    values[name] = None
                    continue
                X, Y = refine(observed, *original, K)
                mm, deg = pose_error(X, truth)
                values[name] = dict(translation_mm=mm, rotation_deg=deg,
                                    heldout_rmse_px=reprojection_rmse(test, X, Y))
            checkpoints[str(attempt)] = values
    return dict(seed=seed, fixture=fixture, clean_heldout_count=len(test), clean_holdout_sha256=test_digest,
                frames=frames, checkpoints=checkpoints)


def summarize(records, shot, metric, margin):
    pairs = []
    for row in records:
        arms = row["checkpoints"][str(shot)]
        if all(arm is not None and arm[metric] is not None for arm in arms.values()):
            pairs.append([arms["baseline"][metric], arms["marker"][metric]])
    result = dict(pairs=len(pairs), planned_pairs=len(records), ci95=None, equivalent=False)
    if not pairs:
        return result
    baseline, marker = np.asarray(pairs).T
    delta = marker - baseline
    mean = np.mean(delta)
    result.update(baseline_mean=float(baseline.mean()), marker_mean=float(marker.mean()), difference=float(mean))
    if len(pairs) > 1:
        half = t.ppf(.975, len(pairs)-1) * delta.std(ddof=1) / np.sqrt(len(pairs))
        lo, hi = float(mean-half), float(mean+half)
        result.update(ci95=[lo, hi], equivalent=len(pairs) == len(records) and -margin < lo and hi < margin)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=DEFAULT_OUTPUT)
    cli.add_argument("--output", type=Path, default=REPORT)
    args = cli.parse_args()
    primary = read(args.trial / "protocol.json")
    if primary["seeds"] != list(SEEDS):
        raise ValueError("Source experiment uses different seeds")
    for name, digest in primary["code"].items():
        if fingerprint(ROOT / name) != digest:
            raise ValueError(f"Changed source experiment dependency {name}")
    robot = RobotModel(robot_version=ROBOT_809)
    records = [compare_seed(args.trial, seed, robot) for seed in SEEDS]
    summary = {str(shot): {metric: summarize(records, shot, metric, margin)
                           for metric, margin in primary["margins"].items()} for shot in CHECKPOINTS}
    counts = {}
    for blurred, label in ((False, "clear"), (True, "blurred")):
        frames = [f for r in records for f in r["frames"] if f["blurred"] == blurred]
        counts[label] = dict(attempts=len(frames), accepted=sum(f["corners"] > 0 for f in frames),
                             accepted_before_blur=sum(f["clean_accepted"] for f in frames),
                             corners=sum(f["corners"] for f in frames))
    write(args.output, dict(protocol=dict(
        design="Exploratory fixed-trajectory solver ablation; both arms use the clean baseline commands.",
        stress="Every fourth training shot (4, 8, ..., 48) uses only the 3-pixel motion kernel from the "
               "combined condition, with its fixed seed-specific direction. All other training images are clean.",
        treatment="Detect once in each shared exposure. Both arms use identical successful ChArUco/PnP "
                  "observations and the same Park initializer; apply frozen post-capture weights only to marker.",
        evaluation="Use the original clean independent holdout for both arms at 12, 24 and 48 shots.",
        contrast="marker minus baseline; two-sided paired Student t intervals across all ten seeds.",
        margins=primary["margins"], seeds=list(SEEDS), code_sha256=fingerprint(Path(__file__)),
        source_protocol_sha256=fingerprint(args.trial / "protocol.json"), model_sha256=fingerprint(MODEL),
        opencv=cv2.__version__, numpy=np.__version__), acceptance=counts, summary=summary, seeds=records))
    print(counts)
    print(summary["48"])


if __name__ == "__main__":
    main()
