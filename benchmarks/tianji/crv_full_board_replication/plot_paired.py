"""Plot within-seed translation differences from analyze.py output."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


STYLES = {
    "crv2023": ("原 CRV", "#20718b", "o", "-"),
    "crv2023_quality": ("仅质量评分", "#387147", "s", "--"),
    "crv2023_anneal": ("仅退火", "#bb6026", "^", "-"),
    "crv2023_quality_anneal": ("质量＋退火", "#9b4668", "D", "--"),
}


def draw(summary, output):
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    choices = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei")
    font = next((name for name in choices if name in fonts), None)
    if font is None:
        raise RuntimeError("Install a Chinese sans-serif font such as Noto Sans CJK SC.")
    plt.rcParams.update({"font.family": font, "font.size": 10, "axes.unicode_minus": False})
    methods = summary["methods"]
    budgets = summary["checkpoints"]
    last = str(budgets[-1])
    seeds = summary["seeds"]

    fig, (spread, trend) = plt.subplots(1, 2, figsize=(11.8, 5.1))
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.23, top=0.75, wspace=0.32)
    fig.text(0.055, 0.93, "整板限制对手眼平移误差的影响", size=19, weight="bold")
    fig.text(0.055, 0.864, f"配对差值＝开启限制后的误差－关闭限制时的误差。正值表示误差增大。共 {len(seeds)} 个种子。",
             size=10.5, color="#46515a")

    for ax in (spread, trend):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#b5bfc2")
        ax.tick_params(color="#b5bfc2")
        ax.grid(axis="y", color="#dee4e6", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.axhline(0, color="#535e66", linewidth=1.05)
        ax.set_ylabel("平移误差差值（mm）")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))

    for position, (method, (label, color, marker, style)) in enumerate(STYLES.items()):
        result = methods[method]
        for i, seed in enumerate(seeds):
            value = result["by_seed"][str(seed)]["checkpoints"][last]["translation_mm"]["delta"]
            if value is not None:
                offset = 0.38 * ((i + 0.5) / len(seeds) - 0.5)
                spread.scatter(position + offset, value, s=38, facecolor="white",
                               edgecolor=color, linewidth=1.3, zorder=3)
        means = [result["checkpoints"][str(b)]["translation_mm"]["mean_delta"] for b in budgets]
        if means[-1] is not None:
            spread.hlines(means[-1], position - 0.26, position + 0.26, color=color,
                          linewidth=3, zorder=4)
        trend.plot(budgets, means, color=color, marker=marker, linestyle=style, label=label,
                   markersize=5, linewidth=1.8)
    spread.set_title(f"第 {last} 拍的逐种子差值", loc="left", weight="bold", pad=11)
    spread.set_xticks(range(len(STYLES)), [style[0] for style in STYLES.values()])
    spread.set_xlim(-0.48, len(STYLES) - 0.52)
    spread.legend(handles=[
        Line2D([], [], linestyle="none", marker="o", markerfacecolor="white",
               markeredgecolor="#535e66", label="单个种子"),
        Line2D([], [], linewidth=3, color="#535e66", label="配对均值"),
    ], frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2)
    trend.set_title("各拍摄预算下的平均差值", loc="left", weight="bold", pad=11)
    trend.set_xticks(budgets if len(budgets) <= 10 else [budgets[0], *budgets[5::6], budgets[-1]])
    trend.set_xlabel("累计拍摄尝试次数")
    trend.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=4,
                 handlelength=1.6, columnspacing=0.9, fontsize=9)
    fig.savefig(output, dpi=230, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(json.loads(args.summary.read_text(encoding="utf-8-sig")), args.output)
