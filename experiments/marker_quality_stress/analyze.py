"""Paired calibration differences, practical equivalence and failures under image defects."""
import argparse
from pathlib import Path
from statistics import fmean

from experiments.board_factorial.analyze import METRICS, stats
from experiments.board_factorial.run import read, write


def endpoint(run, budget):
    rows = run["rows"][:budget]
    end = rows[-1] if len(rows) == budget else {}
    result = {m: end.get(m) for m in (*METRICS, "clean_heldout_rmse_px")}
    result.update(shots=len(rows), valid=sum(r["success"] for r in rows),
                  attained=end.get("translation_mm") is not None)
    return result


def compare(records, conditions, seeds, budget, metric, margin):
    changes, baseline, marker, pairs = {}, [], [], []
    for seed in seeds:
        values = []
        for condition in conditions:
            rec = records[condition, seed]
            a, b = [rec[arm][budget][metric] for arm in ("baseline", "marker")]
            if a is not None and b is not None:
                values.append((a, b))
                pairs.append(dict(seed=seed, condition=condition, delta=b - a))
        if len(values) == len(conditions):
            a, b = (fmean(v[j] for v in values) for j in (0, 1))
            baseline.append(a)
            marker.append(b)
            changes[seed] = b - a
        else:
            changes[seed] = None
    effect = stats(changes)
    bounds = effect["ci95"]
    complete = bool(bounds) and effect["paired"] == len(seeds)
    magnitude = None
    if complete:
        lo, hi = bounds
        magnitude = ("equivalent" if lo > -margin and hi < margin else
                     "deteriorated" if lo > margin else "improved" if hi < -margin else "inconclusive")
    return dict(baseline=fmean(baseline) if baseline else None, marker=fmean(marker) if marker else None,
                paired_change=effect, margin=margin, classification=magnitude or "insufficient",
                noninferior=bool(complete and bounds[1] < margin), paired_cells=len(pairs),
                improved_beyond_margin=sum(p["delta"] < -margin for p in pairs),
                harmed_beyond_margin=sum(p["delta"] > margin for p in pairs),
                worst_cell=max(pairs, key=lambda p: p["delta"], default=None),
                best_cell=min(pairs, key=lambda p: p["delta"], default=None))


def analyze(root):
    protocol = read(root / "protocol.json")
    conditions, seeds, budgets = [protocol[k] for k in ("conditions", "seeds", "checkpoints")]
    margins = {**protocol["margins"], "clean_heldout_rmse_px": protocol["margins"]["heldout_rmse_px"]}
    records = {}
    details = []
    for cond in conditions:
        for seed in seeds:
            pair = {}
            holdout = None
            for arm in ("baseline", "marker"):
                run = read(root / cond / f"seed_{seed}" / arm / "run.json")
                if (run["arm"], run["seed"], run["condition"], run["full_board"]) != (arm, seed, cond, False):
                    raise ValueError(f"Wrong trajectory at {cond}/{seed}/{arm}")
                token = (run["holdout_sha256"], sorted(run["usable_holdout_ids"]), sorted(run["usable_clean_holdout_ids"]))
                if holdout is not None and token != holdout:
                    raise ValueError(f"Different paired held-out frames at {cond}/{seed}")
                holdout = token
                pair[arm] = {b: endpoint(run, b) for b in budgets}
                details.append(dict(condition=cond, seed=seed, arm=arm, fixture=run["fixture"],
                                    completed=run["completed"], stop_reason=run["stop_reason"],
                                    usable_holdouts=len(run["usable_holdout_ids"]),
                                    usable_clean_holdouts=len(run["usable_clean_holdout_ids"]), endpoints=pair[arm]))
            records[cond, seed] = pair

    def group(selected):
        return {b: {m: compare(records, selected, seeds, b, m, margin) for m, margin in margins.items()}
                for b in budgets}

    return dict(protocol=protocol, overall=group(conditions), defects_only=group([c for c in conditions if c != "clean"]),
                by_condition={c: group([c]) for c in conditions}, runs=details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    write(args.output, analyze(args.trial))
