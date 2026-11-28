"""Produce the stage-four threshold supplement report from its measured development runs."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np

from .run import ROOT, fingerprint, read
from .threshold_study import METRICS, checked


SCENES = {"baseline": "原台架", "board_shift": "移板", "remount_dim": "重装相机并调暗照明"}
TITLES = ("手眼平移误差（mm）", "手眼旋转误差（°）", "留出图重投影 RMSE（px）")
STUDY = ROOT / "benchmarks/tianji/threshold_study"
RAW = ROOT / "results/tianji/threshold_study/isaac"


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(cell) for cell in cells) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def fmt(value, digits=5):
    return "—" if not np.isfinite(value) else f"{value:.{digits}f}"


def describe(rule):
    return "，".join(f"{h} 从 {rule[h]['min_samples']} 张起查，领先幅度 > {rule[h]['margin']:g}" for h in ("p", "r"))


def read_trajectories(trial, decision):
    signatures = defaultdict(list)
    metrics = defaultdict(list)
    for cell in decision["cells"]:
        for name, digest in cell["run_sha256"].items():
            path = trial / cell["scene"] / f"seed_{cell['seed']}" / name / "run.json"
            checked(fingerprint(path), digest, str(path))
            rows = read(path)["rows"]
            signatures[name].append(tuple(row["frame"] for row in rows))
            metrics[name].append([[row[key] for key in METRICS] for row in rows])
    return signatures, {k: np.array(v, float) for k, v in metrics.items()}


def plot(curves, output, notes):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC") if f in fonts), "sans-serif")
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False, "font.size": 10})
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.7))
    fig.subplots_adjust(left=.075, right=.978, top=.77, bottom=.195, wspace=.31)
    colors = ("#425b78", "#c26628", "#087f74")
    styles = ("--", "-.", "-")
    markers = ("o", "^", ".")
    for i, ax in enumerate(axes):
        for j, (label, data) in enumerate(curves.items()):
            ax.plot(range(1, len(data) + 1), data[:, i], color=colors[j], linestyle=styles[j],
                    marker=markers[j], markerfacecolor="none" if j < 2 else colors[j],
                    markersize=3.5, linewidth=1.65, label=label)
        ax.set(xlim=(1, 48.5), xticks=(1, 8, 16, 24, 32, 40, 48), xlabel="累计拍摄次数")
        if i < 2:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(TITLES[i], pad=10, fontweight="bold")
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(color="#dce3e7", linewidth=.7)
    fig.text(.057, .93, "48 拍手眼标定误差", fontsize=22, fontweight="bold", color="#263a4b")
    fig.text(.057, .872, "阶段四补测   /   3 个工况 × 6 个开发种子   /   各拍配对均值", fontsize=12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", frameon=False,
               bbox_to_anchor=(.985, .985), ncol=3, fontsize=10)
    fig.text(.065, .05, notes, color="#415263", fontsize=10)
    fig.savefig(output, dpi=165, facecolor="white")
    plt.close(fig)


def report(trial, out):
    screening = read(out / "screening.json")
    protocol = read(out / "protocol.json")
    rules = read(out / "development_rules.json")
    decision = read(out / "decision.json")
    checked(decision["protocol_sha256"], fingerprint(out / "protocol.json"), "Study protocol")
    checked(screening["rules"], rules, "Candidate rules")
    ref = screening["original_reference"]
    winner = decision["development_name"]
    scores = decision["table"]
    cells = decision["cells"]
    signatures, metrics = read_trajectories(trial, decision)
    n = len(cells)
    selected = scores[winner]
    unique = len(set(tuple(s) for name, s in signatures.items() if name != "baseline"))
    matching_paths = [a for a in rules if signatures[a] == signatures[winner]]
    numeric = ("mean_capped_shots", "final_hits", "final_translation_rank")
    tied = [a for a in decision["eligible"] if all(scores[a][k] == selected[k] for k in numeric)]
    delta_base = [c["arms"][winner]["capped_shots"] - c["arms"]["baseline"]["capped_shots"] for c in cells]
    delta_ref = [c["arms"][winner]["capped_shots"] - c["arms"][ref]["capped_shots"] for c in cells]
    def counts(values):
        return " / ".join(str(sum(np.sign(v) == s for v in values)) for s in (-1, 0, 1))
    target = protocol["target"]
    parts = [
        "# 在线质量评估门槛的阶段四补测",
        f"**开发轮入选配置为 `{winner}`**。{describe(rules[winner])}。"
        f"在 {n} 个开发工况与种子配对中，入选组有 {selected['reached']}/{n} 轮达到平移 ≤ {target['translation_mm']:g} mm"
        f" 且旋转 ≤ {target['rotation_deg']:g}°，平均首次达标评分为 {selected['mean_capped_shots']:.2f} 拍。"
        f"首轮代表为 {scores[ref]['mean_capped_shots']:.2f} 拍，纯 CRV＋退火为 {scores['baseline']['mean_capped_shots']:.2f} 拍。"
        "所有方法均以 48 次拍摄尝试为预算，未达标计 49 分，失败帧计入预算。",
        f"相对首轮代表，入选组首次达标更早 / 持平 / 更晚的轮数为 **{counts(delta_ref)}**。"
        f"相对纯基线为 **{counts(delta_base)}**。"
        f"共闭环比较 {len(rules)} 套双门槛配置。按各轮全部 48 个关节指令的有序序列比较，共有 {unique} 种跨轮轨迹结果。"
        "p 与 r 分别根据已实际拍回的照片判断，先触发的模型可以先参与下一拍选点。",
        "## 开发轮的选择依据",
        f"优先保留预算内曾达标轮数至少达到纯基线的组合，再比较平均首次达标评分、第 48 拍仍达标的轮数、"
        "每个配对内末拍平移误差的平均名次。前三项排序量全部并列时按候选名选代表。"
        f"和入选规则在合资格集合中并列的配置为 {', '.join(tied)}（含入选组）。"
        f"与入选规则的所有实际轨迹完全相同的配置为 {', '.join(matching_paths)}（含入选组）。"
        + ("本轮无候选达到基线的预算内达标数，入选组为探索性代表。" if decision["exploratory"] else ""),
        f"相同的 18 条开发主线分别筛查 p 的 {len(screening['ranking']['p'])} 个门槛和 r 的 {len(screening['ranking']['r'])} 个门槛。"
        "对触发后的每个可评分帧，计算用此前均值预测的平方误差减去模型预测的平方误差。逐轮求和后除以 48，再对开发轮等权平均。"
        "闭环候选包括首轮配置、改变检查起点的对照、较高的 r 领先幅度以及按两头预测分数筛入的组合。"
        "选择结论限定在实际闭环比较过的配置与这三个工况。"
        "每个模型还要求近期与累计误差优势、投影尺度覆盖满足条件。p 至少观察到两次成功和两次失败。"
        "起点为 5 时在 5、9、13 等有效样本数检查，起点为 4 时在 4、8、12 等检查，二者也改变了后续检查时点。"
        "全部汇总值来自同一批开发轮，选定门槛的跨种子收益等待独立验证。",
    ]
    by_scene = []
    for scene in protocol["scenes"]:
        subset = [c["arms"] for c in cells if c["scene"] == scene]
        for name, label in (("baseline", "纯基线"), (ref, "首轮门槛"), (winner, "本次入选")):
            attempts = [s[name]["capped_shots"] for s in subset]
            active = [s[name]["first_active"] for s in subset if s[name]["first_active"] is not None]
            by_scene.append([SCENES.get(scene, scene), label, f"{mean(attempts):.2f}",
                             f"{sum(s[name]['reached'] for s in subset)}/{len(subset)}",
                             f"{len(active)}/{len(subset)}", fmt(mean(active), 1) if active else "—"])
    parts.extend(["## 三个工况各自的表现",
                  table(("工况", "方法", "首次达标评分（拍）", "预算内达标", "至少一项参与选点",
                         "首次使用在线评分的平均拍次"), by_scene)])

    def candidate_line(name):
        values = scores[name]
        rule = values["rule"]
        changed = sum(a != b for a, b in zip(signatures[name], signatures[ref], strict=True))
        last = metrics[name][:, -1]
        summary = [fmt(np.mean(column[np.isfinite(column)]), digits) if np.any(np.isfinite(column)) else "—"
                   for column, digits in zip(last.T, (5, 5, 5), strict=True)]
        gates = [f"{rule[h]['min_samples']} / {rule[h]['margin']:g}" if rule[h] else "—" for h in ("p","r")]
        return [name, *gates, changed, f"{values['reached']}/{n}", f"{values['mean_capped_shots']:.2f}",
                f"{values['final_hits']}/{n}", *summary]

    colnames = ("配置", "p 样本数 / 幅度", "r 样本数 / 幅度", "轨迹异于首轮（轮）", "曾达标", "首次达标评分（拍）",
                "末拍达标", "末拍平移（mm）", "末拍旋转（°）", "末拍留出 RMSE（px）")
    purposes = screening["purposes"]
    groups = [
        ("基线和首轮门槛", ["baseline", *[name for name in rules if "original" in purposes[name]]]),
        ("改变 p 的起查样本数", [name for name in rules if "p sample-count comparison" in purposes[name]]),
        ("改变 r 的起查样本数", [name for name in rules if "r sample-count comparison" in purposes[name]]),
        ("同时提前 p 与 r 的起查时点", [name for name in rules if "matched early sample counts" in purposes[name]]),
        ("固定 8 张起查并提高 r 的领先幅度", [name for name in rules if "r margin comparison" in purposes[name]]),
        ("交叉组合两个模型的预测门槛", [name for name in rules if any(p.startswith("distinct-signature") for p in purposes[name])]),
    ]
    if "followup" in protocol:
        first_pass_path = out.parent / "decision.json"
        checked(fingerprint(first_pass_path), protocol["first_pass_decision_sha256"], "First-pass development decision")
        first_pass = read(first_pass_path)
        prior_winner = first_pass["development_name"]
        earlier_count = len(first_pass["table"]) - 1
        added = [name for name in rules if "r margins at selected sample counts" in purposes[name]]
        margin_cases = sorted([prior_winner, *added], key=lambda name: rules[name]["r"]["margin"])
        source_rule = rules[prior_winner]
        p_start = source_rule["p"]["min_samples"]
        r_start = source_rule["r"]["min_samples"]
        lowest = min(scores[a]["mean_capped_shots"] for a in margin_cases)
        fastest = [a for a in margin_cases if scores[a]["mean_capped_shots"] == lowest]
        tied_margins = "、".join(f"{rules[a]['r']['margin']:g}" for a in fastest)
        parts.insert(3,
            f"**追加对照的时间顺序。** 先在 {earlier_count} 套闭环配置中选出 `{prior_winner}`。"
            f"观察该开发结果之后，固定 p 从 {p_start} 张起查、领先幅度 > {source_rule['p']['margin']:g}，"
            f"固定 r 从 {r_start} 张起查，补跑 {len(added)} 套其他 r 领先幅度，在同样的 {n} 条开发主线上获得"
            f"共 {len(margin_cases)} 档幅度的实测对照。r 幅度为 {tied_margins} 时，平均首次达标评分同为 {lowest:.2f} 拍。"
            "整合排序对首次达标同分的配置，继续使用末拍达标数及末拍平移误差名次区分。"
            "[首批补测结果](../补测报告.md) · [追加对照方案](protocol.json)")
        groups.append((f"入选起点的 r 幅度追加对照（p 从 {p_start} 张起，r 从 {r_start} 张起）", margin_cases))
    checked(set(k for _, keys in groups for k in keys), set(scores), "Rules represented in report")
    for label, keys in groups:
        parts.extend([f"### {label}", table(colnames, [candidate_line(k) for k in keys])])
    parts.append("表中“异于首轮”逐轮比较整条指令序列，只要有一拍选择了不同的姿态就计 1 轮。"
                 "末拍误差取有解轮次的均值。每行都给出预算内和末拍两种达标轮数。")

    # Report common-support means so changes between curves at a shot come from the same paired episodes.
    names = ["baseline", ref, winner]
    snapshot = np.stack([metrics[name] for name in names], axis=1)
    supported = np.isfinite(snapshot).all(axis=1)
    count = supported.sum(axis=0)
    averaged = np.divide(np.where(supported[:, None], snapshot, 0).sum(axis=0), count,
                         out=np.full((3, *count.shape), np.nan), where=count > 0)
    curves = dict(zip(("纯 CRV＋退火", "首轮门槛", "补测入选"), averaged, strict=True))
    plot(curves, out / "48拍逐拍对比.png",
         "上图为同一拍三组均有解的开发轮均值。样本数随初始化变化，各拍三项精度与配对数见报告。")
    parts.extend(["## 入选门槛的逐拍标定效果", "![阶段四补测 48 拍三项误差的配对均值](48拍逐拍对比.png)",
                  "每个误差单元格按“基线 / 首轮 / 入选”依次列出。配对数按平移 / 旋转 / 留出 RMSE 顺序列出。"])
    shot_rows = [[shot + 1, " / ".join(map(str,count[shot])),
                  *[" / ".join(fmt(a[shot,i], 6) for a in averaged) for i in range(len(METRICS))]]
                 for shot in range(protocol["budget"])]
    parts.append(table(("拍", "配对数", "平移（mm）", "旋转（°）", "留出 RMSE（px）"), shot_rows))
    parts.append("[补测协议](protocol.json) · [基线筛选](screening.json) · [闭环候选](development_rules.json) · "
                 "[开发结果](decision.json) · [冻结配置](validation_rules.json)")
    (out / "补测报告.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=STUDY / "supplement")
    args = parser.parse_args()
    report(args.trial, args.output)
