"""Paired full-board constraint effects for the single-centre and multi-corner workflows."""
import argparse
import csv
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import fmean, median, stdev
import sys

from scipy.stats import binomtest, t

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmarks.tianji.crv_full_board_replication.analyze import holdout_fingerprint

METHODS = ("crv2023", "crv2023_quality", "crv2023_anneal", "crv2023_quality_anneal")
SEEDS = (601, 607, 613, 617, 619, 631, 641, 643)
BUDGETS = (12, 24, 48)
METRICS = ("translation_mm", "rotation_deg", "heldout_rmse_px")
WORKFLOWS = ("centre", "multi")
CONDITIONS = ("off", "on")


def recorded_multi_methods(protocol, historical_ids):
    """Resolve multi-corner record keys, including the original factorial trial names."""
    modern = tuple(name.replace("crv2023", "crv_board_pose", 1) for name in historical_ids)
    for ids in (modern, historical_ids):
        if len(protocol["methods"]) == len(ids) and set(protocol["methods"]) == set(ids):
            return ids
    raise ValueError("Unexpected CRV methods in multi-corner trial protocol")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(ok, context):
    if not ok:
        raise ValueError(f"Factorial pairing mismatch: {context}")


def trajectory(rows):
    check([r["attempt"] for r in rows] == list(range(1, 49)), "48 consecutive attempted exposures required")
    result = {}
    for budget in BUDGETS:
        part = rows[:budget]
        errors = {}
        for key in METRICS:
            value = part[-1][key]
            errors[key] = None if value in ("", None) else float(value)
            check(errors[key] is None or isfinite(errors[key]), key)
        margins = [float(r["actual_margin_px"]) for r in part]
        check(all(isfinite(x) for x in margins), "actual margin")
        result[budget] = dict(**errors, full=sum(x >= 0 for x in margins),
                              margin8=sum(x >= 8 for x in margins), valid=sum(r["success"] for r in part),
                              corners=sum(r["corner_count"] for r in part), exposures=budget)
    return result


def load_centre(comparison):
    meta = load(comparison)
    check(set(meta["seeds"]) == set(SEEDS) and meta["budget"] == 48 and len(meta["trials"]) == 2, comparison)
    runs, holdouts = {}, {}
    for cond, directory in zip(CONDITIONS, meta["trials"]):
        trial = ROOT / directory
        cfg = load(trial / "run_config.json")
        check(cfg["status"] == "completed" and cfg["backend"] == "isaac-live" and
              bool(cfg.get("full_board")) == (cond == "on") and
              set(cfg["seeds"]) == set(SEEDS) and set(cfg["methods"]) == set(METHODS) and cfg["budget"] == 48, trial)
        audit_rows = table(trial / "board_audit.csv")
        audit = {(int(r["seed"]), r["method"], int(r["attempt"])): r for r in audit_rows}
        check(len(audit) == len(audit_rows) == len(SEEDS) * len(METHODS) * 48, trial / "board_audit.csv")
        for seed in SEEDS:
            fingerprint = holdout_fingerprint(trial, cfg, seed)
            for method in METHODS:
                folder = trial / cfg["run_folders"][str(seed)][method]
                summary = load(folder / "summary.json")
                held = sorted(summary["heldout_ids"])
                usable = sorted(set(held) - {f["id"] for f in summary["heldout_failures"]})
                match = dict(ids=held, usable=usable, sha256=fingerprint)
                check(len(held) == len(set(held)) == 6 and len(usable) == summary["heldout_successes"]
                      and fingerprint and match == holdouts.setdefault(seed, match), folder)
                rows = []
                for row in table(folder / "curve.csv"):
                    i = int(row["attempt"])
                    audited = audit[seed, method, i]
                    success = row["success"] == "True"
                    check(int(audited["valid"]) == success and row["view_id"] == audited["view_id"], folder)
                    rows.append(dict(**{k: row[k] for k in METRICS}, attempt=i, success=success,
                                     actual_margin_px=audited["signed_margin_px"],
                                     corner_count=int(audited["charuco_corners"])))
                record = trajectory(rows)
                check(record[48]["valid"] == summary["successes"], folder)
                published = meta["methods"][method]["by_seed"][str(seed)]["checkpoints"]
                for budget in BUDGETS:
                    for key in METRICS:
                        check(record[budget][key] == published[str(budget)][key][cond], folder)
                runs["centre", cond, seed, method] = record
    return runs, holdouts, meta["trials"]


def load_multi(trial, runs, holdouts, recorded):
    for seed in SEEDS:
        ref = holdouts[seed]
        for method, recorded_method in zip(METHODS, recorded, strict=True):
            for cond in CONDITIONS:
                path = trial / f"seed_{seed}" / cond / recorded_method / "run.json"
                run = load(path)
                check(run["seed"] == seed and run["method"] == recorded_method and
                      run["full_board"] == (cond == "on") and sorted(run["heldout_ids"]) == ref["ids"] and
                      sorted(run["usable_holdout_ids"]) == ref["usable"] and run["holdout_sha256"] == ref["sha256"], path)
                rows = run["rows"]
                check(all(isinstance(r["success"], bool) and isinstance(r["corner_count"], int)
                          and 0 <= r["corner_count"] <= 35 for r in rows), path)
                runs["multi", cond, seed, method] = trajectory(rows)


def stats(values):
    matched = [value for value in values.values() if value is not None]
    positive = sum(x > 1e-12 for x in matched)
    negative = sum(x < -1e-12 for x in matched)
    mean = fmean(matched) if matched else None
    ci = None
    if len(matched) > 1:
        halfwidth = float(t.ppf(.975, len(matched)-1)) * stdev(matched) / sqrt(len(matched))
        ci = [mean-halfwidth, mean+halfwidth]
    nonzero = positive + negative
    return dict(by_seed=values, paired=len(matched), missing=len(values)-len(matched),
                mean=mean, median=median(matched) if matched else None, ci95=ci, positive=positive,
                negative=negative, tied=len(matched)-nonzero,
                exact_sign_p=binomtest(positive, nonzero).pvalue if nonzero else (1. if matched else None))


def difference(a, b):
    return None if a is None or b is None else a-b


def result_for(runs, method, budget):
    result = {"cells": {}, "effects": {}, "interaction": {}}
    deltas = {}
    for workflow in WORKFLOWS:
        result["cells"][workflow] = {}
        arms = {}
        for cond in CONDITIONS:
            group = {s: runs[workflow, cond, s, method][budget] for s in SEEDS}
            arms[cond] = group
            summary = {k: sum(x[k] for x in group.values()) for k in ("exposures","full","margin8","valid","corners")}
            summary["mean_corners"] = summary["corners"] / summary["exposures"]
            summary["means"] = {}
            for metric in METRICS:
                valid = [v[metric] for v in group.values() if v[metric] is not None]
                summary["means"][metric] = dict(mean=fmean(valid) if valid else None, n=len(valid))
            result["cells"][workflow][cond] = dict(**summary, by_seed=group)
        effects = {}
        for metric in METRICS:
            values = {s: difference(arms["on"][s][metric], arms["off"][s][metric]) for s in SEEDS}
            deltas[workflow, metric] = values
            effects[metric] = stats(values)
        result["effects"][workflow] = effects
    for metric in METRICS:
        values = {s: difference(deltas["multi", metric][s], deltas["centre", metric][s]) for s in SEEDS}
        result["interaction"][metric] = stats(values)
    return result


def analyze(trial, centre):
    runs, holdouts, sources = load_centre(centre)
    recorded = recorded_multi_methods(load(trial / "protocol.json"), METHODS)
    load_multi(trial, runs, holdouts, recorded)
    budgets = {}
    for budget in BUDGETS:
        methods = {key: result_for(runs, name, budget) for key, name in zip(recorded, METHODS, strict=True)}
        overall = {}
        for metric in METRICS:
            pooled = {}
            for key in (*WORKFLOWS, "interaction"):
                per_seed = {}
                for seed in SEEDS:
                    effects = [data["interaction"] if key == "interaction" else data["effects"][key]
                               for data in methods.values()]
                    values = [effect[metric]["by_seed"][seed] for effect in effects]
                    per_seed[seed] = fmean(values) if None not in values else None
                pooled[key] = stats(per_seed)
            overall[metric] = pooled
        budgets[budget] = dict(methods=methods, averaged_within_seed=overall)
    return dict(seeds=SEEDS, methods=recorded, source_centre_trials=sources, source_multi_trial=trial.name,
                holdouts=holdouts, intervals="95% paired Student t interval on the mean over seeds",
                sign_test="Exact two-sided binomial sign test over non-tied paired seeds, tie tolerance 1e-12",
                interaction="(multi ON - multi OFF) - (centre ON - centre OFF)",
                primary="48-attempt translation interaction averaged across four policies within each seed",
                budgets=budgets)


def plot(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import numpy as np
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family": next((f for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC")
                                               if f in fonts), "sans-serif"), "axes.unicode_minus": False})
    data = result["budgets"][48]
    labels = ("原 CRV", "仅质量", "仅退火", "质量＋退火", "四策略均值")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), constrained_layout=True)
    for ax, title in zip(axes, ("开启整板后，平移误差的变化", "两流程之间的整板效果差（多角点减板心）")):
        ax.set_title(title)
        ax.axhline(0., lw=1, color="#555555")
        ax.set_xticks(range(5), labels, rotation=14)
        ax.set_ylabel("配对差值（mm）")
        ax.grid(axis="y", alpha=.24)
        ax.spines[["top","right"]].set_visible(False)
    for i, name in enumerate((*result["methods"], "all")):
        for wf, offset, color, label in (("centre", -.11, "#225b83", "板心＋固定朝向"),
                                         ("multi", .11, "#aa4c28", "多角点＋多朝向"),
                                         ("interaction", 0., "#3f6453", "差中之差")):
            if name == "all":
                stat = data["averaged_within_seed"]["translation_mm"][wf]
            elif wf == "interaction":
                stat = data["methods"][name]["interaction"]["translation_mm"]
            else:
                stat = data["methods"][name]["effects"][wf]["translation_mm"]
            ax = axes[int(wf == "interaction")]
            if wf == "interaction":
                observations = [v for v in stat["by_seed"].values() if v is not None]
                ax.scatter(i+np.linspace(-.16,.16,len(observations)), observations, s=16, alpha=.36, color=color)
            if stat["ci95"] is not None:
                ax.vlines(i+offset,*stat["ci95"], color=color, lw=1.6)
            if stat["mean"] is not None:
                ax.scatter(i+offset,stat["mean"],marker="D",s=31,color=color,label=label if i == 0 else None)
    axes[0].legend(frameon=False)
    fig.suptitle("第 48 拍平移误差 · 八轮配对均值与 95% 置信区间", fontsize=15)
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True, type=Path)
    parser.add_argument("--center", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    result = analyze(args.trial, args.center)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.plot:
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        plot(result, args.plot)
