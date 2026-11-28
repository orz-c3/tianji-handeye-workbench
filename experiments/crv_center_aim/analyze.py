"""Summarize the paired joint-sampling versus center-aimed base CRV pilot."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


ARMS = ("joint", "position_control", "center")
METRICS = ("translation_mm", "rotation_deg", "heldout_rmse_px")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def paired_metric(pairs, shot, metric, reference):
    values = []
    for seed, runs in pairs.items():
        a, b = (runs[arm]["checkpoints"][str(shot)][metric] for arm in (reference, "center"))
        if a is not None and b is not None:
            values.append((seed, a, b))
    if not values:
        return {"n": 0}
    baseline, center = np.asarray([row[1:] for row in values]).T
    delta = center - baseline
    mean = float(delta.mean())
    interval = None
    if len(delta) > 1:
        halfwidth = t.ppf(.975, len(delta)-1) * delta.std(ddof=1) / np.sqrt(len(delta))
        interval = [float(mean-halfwidth), float(mean+halfwidth)]
    return dict(n=len(delta), reference_mean=float(baseline.mean()), center_mean=float(center.mean()),
                center_minus_reference=mean, paired_t95=interval, center_lower=int((delta < 0).sum()),
                by_seed=[dict(seed=s, reference=a, center=b) for s, a, b in values])


def summarize(trial):
    protocol = read(trial / "protocol.json")
    pairs, holdouts = {}, {}
    for seed in protocol["seeds"]:
        folder = trial / f"seed_{seed}"
        runs = {arm: read(folder / arm / "run.json") for arm in ARMS}
        for arm, run in runs.items():
            if (run["method"] != arm or run["seed"] != seed or len(run["rows"]) != 24
                    or [r["attempt"] for r in run["rows"]] != list(range(1, 25))):
                raise ValueError(f"Incomplete trajectory {folder}/{arm}")
        if any(r["usable_holdout_ids"] != runs["center"]["usable_holdout_ids"] for r in runs.values()):
            raise ValueError(f"Unmatched holdouts in {folder}")
        holdouts[seed] = len(runs["joint"]["usable_holdout_ids"])
        pairs[seed] = runs
    checkpoints = {arm: {shot: {m: paired_metric(pairs, shot, m, arm) for m in METRICS}
                         for shot in (12, 24)} for arm in ("joint", "position_control")}
    acquisition = {}
    for arm in ARMS:
        rows = [r for runs in pairs.values() for r in runs[arm]["rows"]]
        offsets = [r["board_center_offset_px"] for r in rows]
        acquisition[arm] = dict(attempts=len(rows), usable=sum(r["success"] for r in rows),
                                full=sum(r["actual_margin_px"] >= 0 for r in rows),
                                mean_corners=float(np.mean([r["corner_count"] for r in rows])),
                                mean_board_center_offset_px=float(np.mean(offsets)),
                                median_board_center_offset_px=float(np.median(offsets)))
    return dict(seeds=list(pairs), usable_holdouts=holdouts, acquisition=acquisition,
                checkpoints=checkpoints)


def plot_translation(trial, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next((name for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC")
                                        if name in installed), "sans-serif")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4), sharey=True, constrained_layout=True)
    positions = (0, 1, 2)
    for ax, shot in zip(axes, (12, 24)):
        comparisons = result["checkpoints"]
        joint = {row["seed"]: row for row in comparisons["joint"][shot]["translation_mm"]["by_seed"]}
        controls = comparisons["position_control"][shot]["translation_mm"]["by_seed"]
        values = [[joint[row["seed"]]["reference"], row["reference"], row["center"]]
                  for row in controls if row["seed"] in joint]
        for line in values:
            ax.plot(positions, line, color="#859aa8", lw=1, marker="o", ms=4, alpha=.75)
        ax.plot(positions, np.mean(values, axis=0), color="#054d58", lw=2.7, marker="D", ms=6)
        ax.set_title(f"{shot} 拍")
        ax.set_xticks(positions, ("现有关节采样", "同位置对照", "朝向板心"))
        ax.set_xlim(-.18, 2.18)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("手眼平移误差（mm）")
    fig.suptitle("基础 CRV 各轮配对结果 · 细线为单轮，粗线为均值")
    fig.savefig(trial / "配对平移误差.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    trial = parser.parse_args().trial
    result = summarize(trial)
    (trial / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    plot_translation(trial, result)
