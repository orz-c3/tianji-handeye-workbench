"""Plot paired hand-eye translation error changes at each acquisition budget."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt, ticker


SCENE_LABELS = {"baseline": "原台架", "board_shift": "移动标定板", "remount_dim": "重装相机并调暗灯光"}


def plot(comparison, output, treatment="逐码识别概率"):
    font_names = {f.name for f in font_manager.fontManager.ttflist}
    font = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in font_names),
                "sans-serif")
    groups = [("三场景平均", comparison["overall"])]
    groups.extend((SCENE_LABELS[scene], comparison["by_scene"][scene]) for scene in comparison["scenarios"])
    budgets = sorted(map(int, comparison["overall"]))
    with plt.rc_context({"font.family": font, "axes.unicode_minus": False, "font.size": 10}):
        fig, axes = plt.subplots(1, len(budgets), figsize=(11.8, 3.95), sharex=True, sharey=True)
        for ax, budget in zip(axes, budgets):
            ax.axhspan(-.45, .45, color="#eef4f5", zorder=0)
            ax.axvline(0, lw=1, ls="--", color="#697983", zorder=1)
            for row, (_, group) in enumerate(groups):
                change = group[str(budget)]["translation_mm"]["paired_change"]
                mean, limits = change["mean"], change["ci95"]
                if mean is None:
                    continue
                color = "#006761" if row == 0 else "#345875"
                if limits is not None:
                    ax.hlines(row, *limits, lw=2, color=color)
                    ax.vlines(limits, row-.08, row+.08, lw=1.3, color=color)
                ax.scatter(mean, row, marker="D" if row == 0 else "o", s=39, color=color, zorder=3)
            ax.set_title(f"{budget} 拍", fontsize=13, pad=10)
            ax.grid(axis="x", color="#dce1e4", lw=.7)
            ax.set_axisbelow(True)
            ax.tick_params(axis="both", length=0, pad=6, colors="#364750")
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#aebbc2")
            ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:.3f}".rstrip("0").rstrip(".") if x else "0"))
        endpoints = [abs(bound) for _, group in groups for budget in budgets
                     for bound in (group[str(budget)]["translation_mm"]["paired_change"]["ci95"] or [])]
        width = max(endpoints, default=.01) * 1.08 or .01
        axes[0].set(xlim=(-width, width), ylim=(len(groups)-.58, -.56))
        axes[0].set_yticks(range(len(groups)), labels=[label for label, _ in groups])
        fig.suptitle(f"加入{treatment}后，手眼平移误差改变了多少？", fontsize=16, y=.98)
        fig.text(.5, .115, "配对平移误差差值（mm）   ·   负值表示实验组误差减小", ha="center", fontsize=10.5)
        fig.text(.5, .028, f"点为配对均值，横线为按 {len(comparison['seeds'])} 个种子计算的 95% 置信区间。"
                            "整体结果先对同一种子的三个场景等权平均。", ha="center", color="#485b64", fontsize=9)
        fig.subplots_adjust(top=.79, bottom=.25, left=.16, right=.978, wspace=.12)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=165, facecolor="white", bbox_inches="tight", pad_inches=.15)
        plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--comparison", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--treatment", default="逐码识别概率")
    args = cli.parse_args()
    plot(json.loads(args.comparison.read_text(encoding="utf-8-sig")), args.output, args.treatment)
