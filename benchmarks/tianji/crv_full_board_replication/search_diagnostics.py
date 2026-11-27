"""Compare search behavior in two completed CRV trials using their saved decision logs."""
import argparse
import json
from pathlib import Path
from statistics import fmean, pstdev


METHODS = ("crv2023", "crv2023_quality", "crv2023_anneal", "crv2023_quality_anneal")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def active_shots(folder):
    measured = {m["id"]: m for m in load_json(folder / "measurements.json")}
    shots = []
    with (folder / "decisions.jsonl").open(encoding="utf-8-sig") as lines:
        for line in lines:
            decision = json.loads(line)
            if decision["selection_phase"] != "information_gain":
                continue
            view_id = decision["view_id"]
            # The original CRV records predictions in each candidate row.
            selected = next(r for r in decision["candidate_scores"] if r["view_id"] == view_id)
            observation = measured.get(view_id)
            actual = None
            if observation is not None:
                actual = (*observation["reference_pixel"], observation["reference_depth_m"])
            shots.append(dict(predicted=(*selected["predicted_pixel"], selected["predicted_depth_m"]),
                              actual=actual, annealing=decision.get("annealing")))
    return shots


def spread(points):
    if not points:
        return None
    u, v, z = zip(*points)
    return dict(u_sd_px=pstdev(u), v_sd_px=pstdev(v), raw_depth_sd_mm=1000 * pstdev(z))


def summarize(shots):
    valid = [s["actual"] for s in shots if s["actual"] is not None]
    result = dict(active_selections=len(shots), valid_centres=len(valid),
                  predicted_centre_spread=spread([s["predicted"] for s in shots]),
                  measured_valid_centre_spread=spread(valid))
    audits = [s["annealing"] for s in shots if s["annealing"] is not None]
    if audits:
        wins = sum(a["winner"] == "continuous" for a in audits)
        result["annealing"] = dict(
            searches=len(audits), continuous_wins=wins, continuous_win_fraction=wins / len(audits),
            proposals=sum(a["steps"] for a in audits),
            feasible=sum(a["feasible"] for a in audits),
            feasible_per_search=fmean(a["feasible"] for a in audits),
            mean_predicted_gain_improvement_pct=100 * fmean(
                (a["final_score"] - a["start_score"]) / a["start_score"] for a in audits),
        )
    return result


def trial_results(trial, config):
    result = {}
    for method in METHODS:
        pooled, per_seed = [], {}
        for seed in config["seeds"]:
            folder = trial / config["run_folders"][str(seed)][method]
            shots = active_shots(folder)
            per_seed[str(seed)] = summarize(shots)
            pooled.extend(shots)
        result[method] = dict(pooled=summarize(pooled), per_seed=per_seed)
    return result


def compare(off, on):
    old, new = (load_json(p / "run_config.json") for p in (off, on))
    if old.get("full_board", False) or not new.get("full_board", False):
        raise ValueError("Expected the unrestricted trial first and the full-board trial second.")
    if set(old["seeds"]) != set(new["seeds"]) or old["budget"] != new["budget"]:
        raise ValueError("Trials must use matching seeds and budgets.")
    for config in (old, new):
        if config["status"] != "completed" or not set(METHODS).issubset(config["methods"]):
            raise ValueError("Both trials must contain completed runs of the four CRV methods.")
    return dict(
        seeds=old["seeds"], budget=old["budget"],
        population="Active information-gain shots only. Measured spread uses successful centre/depth observations.",
        pooling="Pooled SD is a population SD across shots. Per-seed SD uses shots from that seed only.",
        off=trial_results(off, old), on=trial_results(on, new),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("off_trial", type=Path)
    parser.add_argument("on_trial", type=Path)
    parser.add_argument("--output", type=Path, help="Write JSON to this path (defaults to stdout).")
    args = parser.parse_args()
    report = json.dumps(compare(args.off_trial, args.on_trial), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)
