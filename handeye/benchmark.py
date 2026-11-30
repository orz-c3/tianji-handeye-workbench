"""Paired view-selection benchmark with a common split and bootstrap per seed."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from .experiment import METHODS, NBV_METHODS, RGBD_METHODS, ROOT, run
from .robot_versions import add_robot_argument


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_robot_argument(p)
    p.add_argument("--backend", choices=["auto", "replay", "pinhole"], default="auto")
    p.add_argument("--solver", choices=["park", "cvg25"], help="Legacy option for paired policy runs")
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--dataset", type=Path, help="Override the default dataset for a single layout")
    inputs.add_argument("--paired-captures", type=Path, help="Use a freshly recorded seed_<seed> dataset for each pair")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--methods", nargs="+", choices=METHODS)
    group.add_argument("--policies", nargs="+", choices=NBV_METHODS, help="Legacy list of view policies")
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 2023])
    p.add_argument("--budget", type=int, help="Default: 48 for RGB-D comparisons, 12 otherwise")
    p.add_argument("--scene-seed", type=int, default=2023)
    p.add_argument("--output", type=Path, default=ROOT / "benchmarks" / "tianji")
    args = p.parse_args()
    if args.methods and args.solver:
        p.error("--methods specifies complete methods; omit --solver.")
    selections = args.methods or args.policies or ["random", "diversity", "information"]
    grid_methods = set(RGBD_METHODS)
    rgbd_methods = grid_methods | {"dvqf"}
    if args.budget is None:
        args.budget = 48 if set(selections) <= rgbd_methods else 12
    if args.paired_captures and (args.backend == "pinhole" or not set(selections) <= rgbd_methods):
        p.error("--paired-captures requires replay of recorded RGB-D methods")
    legacy = args.solver is not None or args.policies is not None
    dest = args.output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    args.output = dest
    rows = []
    metrics = ["translation_mm", "rotation_deg", "heldout_rmse_px"]
    fields = ["robot_version", "model_id", "urdf_sha256", "method", "policy", "solver", "seed", "backend", "successes",
              "heldout_successes", *metrics]
    if args.solver == "cvg25" or grid_methods.intersection(selections):
        fields.extend(["depth_scale", "registration_rmse_m"])
    for seed in args.seeds:
        if args.paired_captures:
            args.dataset = args.paired_captures / f"seed_{seed}"
            args.backend = "replay"
            args.output = dest / f"seed_{seed}"
        for selection in selections:
            args.seed = seed
            args.method = None if legacy else selection
            args.policy = selection if legacy else None
            folder = run(args)
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            rows.append({**{k: summary.get(k) for k in fields}, "folder": str(folder.relative_to(dest))})
    with (dest / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for method, policy in dict.fromkeys((r["method"], r["policy"]) for r in rows):
        group = [r for r in rows if (r["method"], r["policy"]) == (method, policy)]
        values = []
        for key, unit in zip(metrics, ("mm", "deg", "px")):
            valid = [row[key] for row in group if row[key] is not None]
            values.append(f"{np.mean(valid):.4f} {unit}" if valid else "n/a")
        print(f"{method} / {policy}: " + ", ".join(values))
    print(f"COMPARISON {dest.resolve()}")


if __name__ == "__main__":
    main()
