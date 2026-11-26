"""Offline candidate-ranking check using the views actually attempted in each NBV run."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .cvg25 import fit_rgbd
from .experiment import board_pose, measure, reprojection_rmse
from .policies import Candidate
from .vision import cv2


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _holdout_observations(capture, summary):
    manifest = _read(capture / "manifest.json")
    views = {v["id"]: v for v in manifest["views"]}
    tested = []
    for view_id in summary["heldout_ids"]:
        record = views[view_id]
        data = np.fromfile(capture / record["image"], dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Unreadable holdout image {record['image']}")
        pose = record.get("T_measured", record["T_base_gripper"])
        view = Candidate(view_id, np.array(record["q"]), np.array(pose))
        try:
            tested.append(measure(view, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        except ValueError:
            continue
    if len(tested) != summary["heldout_successes"]:
        raise ValueError(f"Holdout detections disagree with saved run: {capture}")
    return tested


def _fit_and_evaluate(records, summary, tested):
    X, _, _ = fit_rgbd([s["T_base_gripper"] for s in records], [s["reference_pixel"] for s in records],
                       [s["reference_depth_m"] for s in records], summary["reference_point_base"], summary["K"])
    posed = [s for s in records if s["T_camera_board"] is not None]
    if not posed:
        return None
    Y = board_pose(np.array([s["T_base_gripper"] for s in posed]), X,
                   np.array([s["T_camera_board"] for s in posed]))
    return reprojection_rmse(tested, X, Y)


def _correlations(rows):
    pairs = [(r["predicted_gain"], r["heldout_reduction_px"]) for r in rows
             if r["predicted_gain"] is not None and r["heldout_reduction_px"] is not None]
    output = dict(n=len(pairs), pearson=None, spearman=None)
    if len(pairs) >= 3:
        x, y = np.asarray(pairs).T
        if np.ptp(x) > 0 and np.ptp(y) > 0:
            output.update(pearson=float(np.corrcoef(x, y)[0, 1]),
                          spearman=float(np.corrcoef(rankdata(x), rankdata(y))[0, 1]))
    return output


def audit_run(run, capture):
    summary = _read(run / "summary.json")
    saved = _read(run / "measurements.json")
    measurements = {o["id"]: o for o in saved}
    decisions = [json.loads(line) for line in (run / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    order = [d["view_id"] for d in decisions]
    if (len(set(order)) != len(order) or len(order) != summary["budget"]
            or len(measurements) != summary["successes"] or not set(measurements).issubset(order)):
        raise ValueError(f"Invalid acquisition sequence: {run}")
    with (run / "curve.csv").open(encoding="utf-8-sig", newline="") as f:
        curve = list(csv.DictReader(f))
    scored = [d for d in decisions if d["selection_phase"] == "information_gain"]
    if not scored or not summary["heldout_successes"]:
        return []
    tested = _holdout_observations(capture, summary)
    targets = [round(summary["budget"] * fraction / 3) for fraction in (1, 2)]
    checkpoints = sorted({scored[0]["attempt"]} | {
        min(scored, key=lambda d: abs(d["attempt"] - target))["attempt"] for target in targets})
    states = []
    for attempt in checkpoints:
        decision = decisions[attempt - 1]
        prior = [measurements[i] for i in order[:attempt-1] if i in measurements]
        baseline = _fit_and_evaluate(prior, summary, tested)
        recorded_baseline = curve[attempt-2]["heldout_rmse_px"]
        if baseline is not None and (not recorded_baseline or
                                     not np.isclose(baseline, float(recorded_baseline), atol=1e-7, rtol=1e-7)):
            raise ValueError(f"Reconstructed pre-decision RMSE differs: {run}, attempt {attempt}")
        remaining_observed = set(order[attempt-1:])
        candidate_ids = {s["view_id"] for s in decision["candidate_scores"]}
        if not remaining_observed.issubset(candidate_ids) or candidate_ids.intersection(order[:attempt-1]):
            raise ValueError(f"Candidate list disagrees with observed choices at attempt {attempt}")
        if summary["budget"] == 48 and candidate_ids != remaining_observed:
            raise ValueError(f"Unexpected candidates in the complete 48-view run at attempt {attempt}")
        rows = []
        for candidate in decision["candidate_scores"]:
            view_id = candidate["view_id"]
            if view_id not in remaining_observed:
                continue
            usable = view_id in measurements
            after = _fit_and_evaluate([*prior, measurements[view_id]], summary, tested) if usable else baseline
            reduction = None if baseline is None or after is None else float(baseline - after)
            rows.append(dict(view_id=view_id, predicted_gain=candidate["predicted_gain"],
                             observation_usable=usable, selected=view_id == decision["view_id"],
                             heldout_after_px=after, heldout_reduction_px=reduction))
        selected = next(r for r in rows if r["selected"])
        recorded = curve[attempt - 1]["heldout_rmse_px"]
        if selected["heldout_after_px"] is not None and (not recorded or not np.isclose(
                selected["heldout_after_px"], float(recorded), atol=1e-7, rtol=1e-7)):
            raise ValueError(f"Selected candidate does not reproduce run: {run}, attempt {attempt}")
        states.append(dict(seed=summary["seed"], attempt=attempt, heldout_before_px=baseline,
                           candidate_count=len(candidate_ids), observed_candidate_count=len(rows),
                           with_failures=_correlations(rows),
                           usable_only=_correlations([r for r in rows if r["observation_usable"]]),
                           candidates=rows))
    return states


def _aggregate(states, key):
    rows = [r for state in states for r in state["candidates"]
            if key == "with_failures" or r["observation_usable"]]
    output = dict(pooled=_correlations(rows), mean_within_state={}, states_with_correlation={})
    for metric in ("pearson", "spearman"):
        values = [s[key][metric] for s in states if s[key][metric] is not None]
        output["mean_within_state"][metric] = float(np.mean(values)) if values else None
        output["states_with_correlation"][metric] = len(values)
    return output


def audit_trial(trial, capture_root=None, capture_dirs=None):
    """Verify predictions against held-out observations for the completed paired runs."""
    trial = Path(trial)
    capture_root = Path(capture_root) if capture_root is not None else trial / "captures"
    summaries = sorted((trial / "runs").glob("seed_*/*_cvg25_nbv/summary.json"))
    if not summaries:
        raise ValueError(f"No completed NBV runs found in {trial}")
    states = []
    seeds = set()
    unscored_seeds = []
    for path in summaries:
        seed_folder = path.parent.parent.name
        if seed_folder in seeds:
            raise ValueError(f"Multiple NBV runs found for {seed_folder}")
        seeds.add(seed_folder)
        capture = capture_root / seed_folder
        if capture_dirs is not None:
            seed = int(seed_folder.removeprefix("seed_"))
            capture = Path(capture_dirs[seed] if seed in capture_dirs else capture_dirs[str(seed)])
        run_states = audit_run(path.parent, capture)
        if not run_states:
            unscored_seeds.append(seed_folder)
        states.extend(run_states)
    result = dict(checkpoints="first scored attempt, scored attempts nearest to one and two thirds of the budget",
                  seeds=sorted(seeds), unit="candidate within a fixed pre-decision state",
                  candidate_scope="only remaining candidates actually attempted in this run",
                  unscored_seeds=unscored_seeds,
                  failed_observation="zero improvement; excluded in usable_only",
                  correlation_counts="finite score and finite before/after held-out RMSE",
                  states=states, with_failures=_aggregate(states, "with_failures"),
                  usable_only=_aggregate(states, "usable_only"))
    path = trial / "candidate_gain_audit.json"
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path, help="Directory containing runs/seed_N and captures/seed_N")
    parser.add_argument("--capture-root", type=Path, help="External directory of paired seed_N capture banks")
    args = parser.parse_args()
    try:
        result = audit_trial(args.trial, args.capture_root)
    except ValueError as exc:
        parser.error(str(exc))
    print(len(result["states"]), "states;", json.dumps(result["with_failures"]), "->",
          args.trial / "candidate_gain_audit.json")


if __name__ == "__main__":
    main()
