"""Pair full-board OFF/ON trials by seed, method and attempted exposure."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


ERRORS = ("translation_mm", "rotation_deg", "heldout_rmse_px")
CHECKPOINTS = (8, 12, 16, 24, 36, 48)
REPO = Path(__file__).resolve().parents[3]
TIE_TOLERANCE = 1e-10


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def open_trial(path):
    config = path / "run_config.json" if path.is_dir() else path
    data = load(config)
    if data["status"] != "completed":
        raise ValueError(f"Incomplete trial: {config}")
    return config.resolve().parent, data


def value(row, column):
    if not row[column]:
        return None
    result = float(row[column])
    return result if math.isfinite(result) else None


def paired(off, on):
    return {"off": off, "on": on, "delta": on - off if None not in (off, on) else None}


def statistics_for(pairs):
    matched = [p for p in pairs if p["delta"] is not None]
    summary = {"paired": len(matched), "off_only": sum(p["off"] is not None and p["on"] is None for p in pairs),
               "on_only": sum(p["off"] is None and p["on"] is not None for p in pairs),
               "neither": sum(p["off"] is None and p["on"] is None for p in pairs)}
    for column in ("off", "on", "delta"):
        values = [p[column] for p in matched]
        summary[f"mean_{column}"] = statistics.fmean(values) if values else None
        summary[f"median_{column}"] = statistics.median(values) if values else None
    summary["lower"] = sum(p["delta"] < -TIE_TOLERANCE for p in matched)
    summary["higher"] = sum(p["delta"] > TIE_TOLERANCE for p in matched)
    summary["tied"] = len(matched) - summary["lower"] - summary["higher"]
    return summary


def inspect_run(trial, cfg, seed, method, budgets):
    folder = trial / cfg["run_folders"][str(seed)][method]
    info = load(folder / "summary.json")
    actions = load(folder / "actions.json")
    with (folder / "curve.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if (info["seed"] != seed or info["method"] != method or len(rows) != cfg["budget"]
            or len(actions) != len(rows) or any(int(r["attempt"]) != i or int(r["view_id"]) != a["id"]
                                                for i, (r, a) in enumerate(zip(rows, actions), 1))):
        raise ValueError(f"Attempt or policy mismatch: {folder}")
    sustained = None
    valid = 0
    checkpoints = {}
    for row in rows:
        attempt = int(row["attempt"])
        t, r = (value(row, k) for k in ERRORS[:2])
        if t is None or r is None or t > 0.5 or r > 0.05:
            sustained = None
        elif sustained is None:
            sustained = attempt
        valid += int(row["success"] == "True")
        if attempt in budgets:
            checkpoints[attempt] = {k: value(row, k) for k in ERRORS}
            checkpoints[attempt]["valid_frames"] = valid
    # Compare actual commanded positions, since numeric view IDs can denote different poses.
    trajectory = [[round(q, 10) for q in a["q"]] for a in actions]
    signature = hashlib.sha256(json.dumps(trajectory).encode()).hexdigest()
    return info, checkpoints, sustained, signature


def holdout_fingerprint(trial, cfg, seed):
    capture_root = cfg.get("capture_root")
    if not capture_root:
        return None
    local_bank = trial / "captures" / f"seed_{seed}"
    folder = local_bank if local_bank.is_dir() else Path(capture_root) / f"seed_{seed}"
    manifest = load(folder / "manifest.json")
    views = {v["id"]: v for v in manifest["views"]}
    digest = hashlib.sha256()
    for view_id in sorted(manifest["holdout_ids"]):
        view = views[view_id]
        digest.update(json.dumps([view_id, view["q"], view.get("T_measured", view["T_base_gripper"])]).encode())
        for key in ("image", "depth"):
            digest.update(hashlib.sha256((folder / view[key]).read_bytes()).digest())
    return digest.hexdigest()


def pooled_interaction(methods, seeds, metric):
    """Use one contrast per seed, giving both quality settings equal weight."""
    grids = ("crv2023", "crv2023_quality")
    annealed = tuple(m + "_anneal" for m in grids)
    by_seed = {}
    for seed in seeds:
        delta = {m: methods[m]["by_seed"][seed]["checkpoints"][48][metric]["delta"] for m in (*grids, *annealed)}
        by_seed[seed] = None
        if all(x is not None for x in delta.values()):
            by_seed[seed] = statistics.fmean(delta[m] for m in annealed) - statistics.fmean(delta[m] for m in grids)
    values = [v for v in by_seed.values() if v is not None]
    positive = sum(v > TIE_TOLERANCE for v in values)
    negative = sum(v < -TIE_TOLERANCE for v in values)
    n = positive + negative
    # Two-sided exact sign test at p=1/2, omitting tied and unavailable seeds.
    tail = sum(math.comb(n, k) for k in range(min(positive, negative) + 1))
    return {"by_seed": by_seed, "mean": statistics.fmean(values) if values else None,
            "median": statistics.median(values) if values else None,
            "positive": positive, "negative": negative, "tied": len(values) - n, "missing": len(seeds) - len(values),
            "sign_test_n": n, "sign_test_p_two_sided": min(1., 2 * tail / 2**n) if n else None}


def compare(off_path, on_path, budgets=None):
    trials = (open_trial(off_path), open_trial(on_path))
    off, on = (cfg for _, cfg in trials)
    if off.get("full_board", False) or not on.get("full_board", False):
        raise ValueError("Expected the unrestricted trial first and full-board trial second.")
    for key in ("backend", "budget", "model_id", "urdf_sha256", "sigma_pixel_px", "sigma_axial_depth_m", "solvers"):
        if off[key] != on[key]:
            raise ValueError(f"Unmatched trial metadata: {key}")
    if off.get("quality_model", {}).get("sha256") != on.get("quality_model", {}).get("sha256"):
        raise ValueError("Different quality models.")
    if set(off["seeds"]) != set(on["seeds"]) or set(off["methods"]) != set(on["methods"]):
        raise ValueError("The trials differ in their seed or method sets.")
    seeds, budget = off["seeds"], off["budget"]
    budgets = sorted(set(budgets if budgets is not None else [b for b in (*CHECKPOINTS, budget) if b <= budget]))
    if not budgets or budgets[0] < 1 or budgets[-1] > budget:
        raise ValueError(f"Checkpoints must be in [1, {budget}].")
    methods = {}
    result = {"trials": [p.relative_to(REPO).as_posix() if p.is_relative_to(REPO) else str(p) for p, _ in trials],
              "backend": off["backend"], "delta": "on minus off", "seeds": seeds, "budget": budget,
              "checkpoints": budgets, "holdout": {}, "methods": methods}
    for seed in seeds:
        hashes = [holdout_fingerprint(p, cfg, seed) for p, cfg in trials]
        identical = hashes[0] == hashes[1] if all(hashes) else None
        if off["backend"] == "isaac-live" and not identical:
            raise ValueError(f"Isaac live holdout RGB, depth or poses are unverified or differ for seed {seed}.")
        result["holdout"][seed] = {"identical_rgb_depth_and_poses": identical}
    for method in off["methods"]:
        by_seed, trajectories = {}, defaultdict(list)
        for seed in seeds:
            a, b = [inspect_run(p, cfg, seed, method, budgets) for p, cfg in trials]
            left, right = a[0], b[0]
            if (left["heldout_ids"] != right["heldout_ids"] or
                    left["heldout_failures"] != right["heldout_failures"]):
                raise ValueError(f"The held-out set evaluated differs for {method}, seed {seed}.")
            result["holdout"][seed].update(total=len(left["heldout_ids"]), usable=left["heldout_successes"])
            by_seed[seed] = {"sustained_attempt": paired(a[2], b[2]), "checkpoints": {
                count: {k: paired(a[1][count][k], b[1][count][k]) for k in (*ERRORS, "valid_frames")}
                for count in budgets}}
            trajectories[(a[3], b[3])].append(seed)
        methods[method] = {
            "by_seed": by_seed,
            "sustained_attempt": statistics_for([v["sustained_attempt"] for v in by_seed.values()]),
            "checkpoints": {count: {k: statistics_for([v["checkpoints"][count][k] for v in by_seed.values()])
                                    for k in (*ERRORS, "valid_frames")} for count in budgets},
            "seed_groups_with_same_paired_command_sequences": list(trajectories.values()),
        }
    interactions = {}
    for grid in ("crv2023", "crv2023_quality"):
        anneal = grid + "_anneal"
        if grid in methods and anneal in methods:
            interactions[grid] = {}
            for count in budgets:
                interactions[grid][count] = {}
                for k in ERRORS:
                    pairs = [paired(methods[grid]["by_seed"][s]["checkpoints"][count][k]["delta"],
                                    methods[anneal]["by_seed"][s]["checkpoints"][count][k]["delta"]) for s in seeds]
                    interactions[grid][count][k] = statistics_for(pairs)
    result["interaction_annealed_delta_minus_grid_delta"] = interactions
    if 48 in budgets and len(interactions) == 2:
        result["interaction_averaged_over_quality_at_48"] = {
            k: pooled_interaction(methods, seeds, k) for k in ("translation_mm", "rotation_deg")}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("off", type=Path)
    parser.add_argument("on", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    output = json.dumps(compare(options.off, options.on, options.budgets), indent=2, ensure_ascii=False, allow_nan=False)
    if options.output:
        options.output.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)
