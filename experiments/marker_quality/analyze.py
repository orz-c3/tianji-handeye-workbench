"""Summarize paired CRV trajectories and uncertainty across independent seeds."""
import argparse
from itertools import product
from pathlib import Path
from statistics import fmean

from experiments.board_factorial.analyze import METRICS, stats, trajectory
from experiments.board_factorial.run import read, write


def compare(blocks, seeds, scenes, shots):
    pairs = [blocks[scene, seed] for scene, seed in product(scenes, seeds)]
    result = {}
    for metric in METRICS:
        def value(pair, arm):
            return pair[arm][shots][metric]

        complete = [p for p in pairs if all(value(p, arm) is not None for arm in ("baseline", "marker"))]
        by_seed = {}
        for seed in seeds:
            matched = [blocks[scene, seed] for scene in scenes]
            by_seed[seed] = (fmean(value(p, "marker") - value(p, "baseline") for p in matched)
                             if all(value(p, arm) is not None for p in matched for arm in ("baseline", "marker"))
                             else None)
        result[metric] = dict(
            baseline=fmean(value(p, "baseline") for p in complete) if complete else None,
            marker=fmean(value(p, "marker") for p in complete) if complete else None,
            paired_cells=len(complete),
            improved_cells=sum(value(p, "marker") < value(p, "baseline") - 1e-12 for p in complete),
            paired_change=stats(by_seed))
    return result


def analyze(trial):
    protocol = read(trial / "protocol.json")
    seeds, scenes, budgets = (protocol[k] for k in ("seeds", "scenarios", "checkpoints"))
    blocks, records = {}, []
    for scene, seed in product(scenes, seeds):
        pair = {}
        held = None
        for arm in ("baseline", "marker"):
            run = read(trial / scene / f"seed_{seed}" / arm / "run.json")
            if (run["seed"], run["arm"], run["method"], run["full_board"]) != (seed, arm, protocol["method"], False):
                raise ValueError(f"Inconsistent trajectory in {scene}/{seed}/{arm}")
            shared = (run["holdout_sha256"], run["usable_holdout_ids"])
            if held is not None and held != shared:
                raise ValueError(f"Different evaluation images in {scene}/{seed}")
            held = shared
            pair[arm] = trajectory(run["rows"])
        blocks[scene, seed] = pair
        records.append(dict(scene=scene, seed=seed, arms=pair))
    def summary(selected):
        return {b: compare(blocks, seeds, selected, b) for b in budgets}

    return dict(primary=protocol["primary"], seeds=seeds, scenarios=scenes,
                contrast=protocol["contrast"], interval=protocol["interval"],
                overall=summary(scenes), by_scene={scene: summary([scene]) for scene in scenes}, records=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, analyze(args.trial))
