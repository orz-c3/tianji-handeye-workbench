"""Audit a completed four-way Isaac trial and its independently rerun replay."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(folder):
    with (folder / "curve.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify(trial, replay):
    cfg, replay_cfg = [read_json(folder / "run_config.json") for folder in (trial, replay)]
    assert cfg["status"] == replay_cfg["status"] == "completed"
    assert cfg["backend"] == "isaac-live" and replay_cfg["backend"] == "replay"
    assert cfg["manifests_sha256"] == replay_cfg["manifests_sha256"]
    assert cfg["quality_model"]["sha256"] == replay_cfg["quality_model"]["sha256"]
    methods = cfg["methods"]
    assert methods == replay_cfg["methods"] and len(methods) == len(set(methods)) == 4
    assert cfg["seeds"] == replay_cfg["seeds"]
    training = read_json(trial / cfg["quality_model"]["file"])["training"]["sources"]
    assert {item["seed"] for item in training}.isdisjoint(cfg["seeds"])
    metrics = ("translation_mm", "rotation_deg", "heldout_rmse_px")
    max_error = dict.fromkeys(metrics, 0.)
    n = 0
    by_seed = {}
    for seed in cfg["seeds"]:
        key = str(seed)
        manifest = read_json(Path(cfg["capture_root"]) / f"seed_{seed}" / "manifest.json")
        ids = {v["id"]: v for v in manifest["views"]}
        by_seed[key] = dict(rendered=len(manifest["capture_order"]), methods={})
        common_plan = None
        for method in methods:
            source = trial / cfg["run_folders"][key][method]
            other = replay / replay_cfg["run_folders"][key][method]
            a, b = rows(source), rows(other)
            assert len(a) == len(b) == cfg["budget"]
            assert len({r["view_id"] for r in a}) == len(a)
            plan = read_json(source / "acquisition_plan.json")
            if common_plan is None:
                common_plan = plan
            assert plan == common_plan, "Initialization or frozen candidate set differed"
            assert read_json(source / "summary.json")["heldout_ids"] == manifest["holdout_ids"]
            decisions = [json.loads(line) for line in (source / "decisions.jsonl").read_text().splitlines()]
            assert len(decisions) == len(a)
            continuous = 0
            for r, repeat, decision in zip(a, b, decisions):
                assert (r["view_id"], r["success"], r["fit_updated"]) == (
                    repeat["view_id"], repeat["success"], repeat["fit_updated"])
                view_id = int(r["view_id"])
                assert decision["view_id"] == view_id and view_id not in manifest["holdout_ids"]
                assert ids[view_id].get("image") and ids[view_id].get("depth")
                anneal = decision.get("annealing")
                if anneal:
                    assert anneal["final_score"] >= anneal["start_score"] - 1e-12
                    if anneal["winner"] == "continuous":
                        assert ids[view_id]["role"] == "annealed" and ids[view_id]["method"] == method
                        continuous += 1
                if "p_valid" in decision and "conditional_gain" in decision:
                    assert 0 <= decision["p_valid"] <= 1
                    assert np.isclose(decision["predicted_gain"], decision["p_valid"] * decision["conditional_gain"])
                for metric in metrics:
                    assert bool(r[metric]) == bool(repeat[metric])
                    if r[metric]:
                        diff = abs(float(r[metric]) - float(repeat[metric]))
                        max_error[metric] = max(max_error[metric], diff)
            n += len(a)
            by_seed[key]["methods"][method] = dict(valid=sum(r["success"] == "True" for r in a),
                                                    continuous_winners=continuous)
    assert max(max_error.values()) < 1e-5, max_error
    return dict(trial=trial.name, replay=replay.name, decisions_reproduced=n,
                max_replay_curve_difference=max_error, rounds=by_seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.trial, args.replay), indent=2))
