"""Compare paired multi-orientation CRV policies across exposure budgets and fixed scenes."""
import argparse
from itertools import product
import json
from pathlib import Path
from statistics import fmean
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.board_factorial.analyze import BUDGETS, CONDITIONS, METRICS, check, load, recorded_multi_methods, stats, trajectory

QUALITY = "crv2023_quality"
ANNEAL = "crv2023_quality_anneal"
METHODS = (QUALITY, ANNEAL)
ILLUSTRATIVE_LIMITS = {"translation_mm": .05, "rotation_deg": .01}


def read_trial(trial):
    protocol = load(trial / "protocol.json")
    seeds, scenes = protocol["seeds"], protocol["scenarios"]
    check(seeds and len(set(seeds)) == len(seeds), "unique seeds required")
    check(scenes and len(set(scenes)) == len(scenes), "unique scenarios required")
    check(tuple(protocol["checkpoints"]) == BUDGETS and protocol["budget"] == max(BUDGETS), "exposure budgets")
    methods = recorded_multi_methods(protocol, METHODS)
    data, fingerprints = {}, {scene: {} for scene in scenes}
    expected_paths = set()
    for scene, seed, switch, method in product(scenes, seeds, CONDITIONS, methods):
        path = trial / scene / f"seed_{seed}" / switch / method / "run.json"
        expected_paths.add(path)
        run = load(path)
        check(run["seed"] == seed and run["method"] == method and run["full_board"] is (switch == "on"), path)
        held, usable, digest = sorted(run["heldout_ids"]), sorted(run["usable_holdout_ids"]), run["holdout_sha256"]
        check(held and len(held) == len(set(held)) and len(usable) == len(set(usable))
              and set(usable) <= set(held), f"holdout IDs {path}")
        check(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), f"holdout SHA256 {path}")
        reference = dict(ids=held, usable_ids=usable, sha256=digest)
        check(fingerprints[scene].setdefault(seed, reference) == reference, f"different paired holdouts {path}")
        rows = run["rows"]
        check(len({row["frame"] for row in rows}) == len(rows), f"duplicate training command {path}")
        check(all(isinstance(row["success"], bool) and isinstance(row["corner_count"], int)
                  and 0 <= row["corner_count"] <= 35 for row in rows), f"corner detections {path}")
        for budget, observation in trajectory(rows).items():
            check(all(observation[k] is None or observation[k] >= 0 for k in METRICS), f"negative error {path}")
            check(usable or observation["heldout_rmse_px"] is None, f"no usable validation images {path}")
            data[scene, seed, budget, switch, method] = observation
    check(set(trial.glob("*/seed_*/*/*/run.json")) == expected_paths, "unexpected trajectories in trial")
    return protocol, data, fingerprints


def summarize_cell(records):
    records = list(records)
    counts = {field: sum(rec[field] for rec in records) for field in ("exposures", "valid", "full", "margin8", "corners")}
    means = {}
    for metric in METRICS:
        measured = [rec[metric] for rec in records if rec[metric] is not None]
        means[metric] = dict(n=len(measured), mean=fmean(measured) if measured else None,
                             q90=float(np.quantile(measured, .9)) if measured else None)
    passes = sum(all(rec[k] is not None and rec[k] <= limit for k, limit in ILLUSTRATIVE_LIMITS.items())
                 for rec in records)
    return dict(n=len(records), metrics=means, **counts, valid_fraction=counts["valid"] / counts["exposures"],
                full_fraction=counts["full"] / counts["exposures"],
                illustrative_joint=dict(passed=passes, total=len(records), fraction=passes / len(records)))


def paired(data, scenes, seeds, baseline, comparison):
    """Average the paired change across all specified scenes within each seed before inference."""
    results = {}
    for metric in METRICS:
        changes, paired_baselines = {}, []
        for seed in seeds:
            before = [data[(scene, seed) + baseline][metric] for scene in scenes]
            after = [data[(scene, seed) + comparison][metric] for scene in scenes]
            if None in before or None in after:
                changes[seed] = None
                continue
            changes[seed] = fmean(b - a for a, b in zip(before, after))
            paired_baselines.append(fmean(before))
        effect = stats(changes)
        base = fmean(paired_baselines) if paired_baselines else None
        effect.update(n=effect.pop("paired"), paired_baseline_mean=base,
                      relative_mean_change_pct=100 * effect["mean"] / base if base else None)
        results[metric] = effect
    return results


def results_for(data, scenes, seeds, methods):
    quality, anneal = methods
    cells, annealing, full_board, original_pair, extra_shots = {}, {}, {}, {}, {}
    for budget in BUDGETS:
        cells[budget] = {}
        annealing[budget] = {}
        for switch in CONDITIONS:
            cells[budget][switch] = {
                method: summarize_cell(data[scene, seed, budget, switch, method]
                                       for scene, seed in product(scenes, seeds)) for method in methods}
            annealing[budget][switch] = paired(data, scenes, seeds, (budget, switch, quality), (budget, switch, anneal))
        full_board[budget] = {
            method: paired(data, scenes, seeds, (budget, "off", method), (budget, "on", method)) for method in methods}
        original_pair[budget] = paired(data, scenes, seeds, (budget, "off", quality), (budget, "on", anneal))
    for earlier, later in zip(BUDGETS, BUDGETS[1:]):
        changes = {}
        for switch in CONDITIONS:
            changes[switch] = {method: paired(data, scenes, seeds, (earlier, switch, method), (later, switch, method))
                               for method in methods}
        extra_shots[f"{earlier}_to_{later}"] = changes
    return dict(cells=cells, annealing=annealing, full_board=full_board, original_pair=original_pair,
                extra_shots=extra_shots)


def analyze(trial):
    protocol, data, fingerprints = read_trial(trial)
    scenes, seeds = protocol["scenarios"], protocol["seeds"]
    methods = recorded_multi_methods(protocol, METHODS)
    return dict(protocol=protocol, pairing=dict(complete_trajectories=len(data) // len(BUDGETS),
                expected_trajectories=len(scenes) * len(seeds) * len(METHODS) * len(CONDITIONS), holdouts=fingerprints),
                descriptive="Equal weight for each scene-seed, q90 is the empirical 90th percentile with linear interpolation.",
                inference="Pointwise 95% paired Student t interval across seeds. Each seed contributes a mean over all fixed scenes in the comparison. Only complete scene sets enter a paired contrast. Ties have absolute change <= 1e-12. No multiplicity adjustment.",
                directions=dict(annealing="quality+annealing minus quality at fixed board switch",
                                full_board="board on minus off for fixed method",
                                original_pair="quality+annealing with board on minus quality with board off",
                                extra_shots="later attempted exposure count minus earlier, same trajectory"),
                illustrative_joint_limits_inclusive=ILLUSTRATIVE_LIMITS,
                overall=results_for(data, scenes, seeds, methods),
                by_scenario={scene: results_for(data, [scene], seeds, methods) for scene in scenes})


def plot(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fonts = {font.name for font in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC") if f in fonts), "sans-serif")
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False})
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.7), sharex=True)
    colors = {"off": "#1c6288", "on": "#b75524"}
    labels = {"off": "整板关", "on": "整板开"}
    titles = ("平移误差（mm）", "旋转误差（°）", "留出重投影误差（px）")
    overall = result["overall"]
    quality, anneal = recorded_multi_methods(result["protocol"], METHODS)
    for col, (metric, title) in enumerate(zip(METRICS, titles)):
        top, bottom = axes[:, col]
        top.set_title(title, fontweight="bold")
        bottom.axhline(0, color="#677079", lw=.9)
        for switch in CONDITIONS:
            for method, style, marker in ((quality, "-", "o"), (anneal, "--", "s")):
                means = [overall["cells"][b][switch][method]["metrics"][metric]["mean"] for b in BUDGETS]
                label = ("质量" if method == quality else "质量＋退火") + " · " + labels[switch]
                top.plot(BUDGETS, means, color=colors[switch], marker=marker, ls=style, label=label)
            shift = -.55 if switch == "off" else .55
            for b in BUDGETS:
                effect = overall["annealing"][b][switch][metric]
                x = b + shift
                if effect["ci95"] is not None:
                    bottom.vlines(x, *effect["ci95"], color=colors[switch], lw=1.5)
                    bottom.scatter([x, x], effect["ci95"], color=colors[switch], marker="_", s=44)
                if effect["mean"] is not None:
                    bottom.scatter(x, effect["mean"], color=colors[switch], s=22, zorder=3)
        bottom.set_xlabel("累计拍数")
        for ax in (top, bottom):
            ax.set_xticks(BUDGETS)
            ax.set_xlim(8, 52)
            ax.grid(axis="y", alpha=.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.ticklabel_format(useOffset=False, style="plain", axis="y")
    axes[0, 0].set_ylabel("各场景与种子的平均误差")
    axes[1, 0].set_ylabel("加退火后的配对误差变化")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(.5, .936))
    fig.suptitle("多角点板位姿与多朝向选点下的手眼标定精度", y=.982, fontsize=17)
    fig.text(.5, .012, "下排为开启退火减去关闭退火，负值表示开启退火后误差更小。误差线为按种子配对的 95% 置信区间。",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=.10, right=.982, top=.82, bottom=.105, wspace=.35, hspace=.28)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=.14)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    result = analyze(args.trial)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    if args.plot:
        plot(result, args.plot)
