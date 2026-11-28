"""Plot paired changes in calibration error alongside the prespecified equivalence margin."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import FuncFormatter

from experiments.board_factorial.run import read

NAMES = {"clean": "清晰", "defocus": "局部失焦", "motion": "运动模糊", "print_fade": "印刷褪色",
         "print_warp": "印刷几何变形", "combined": "复合缺陷"}


def plot(comparison, output):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next((s for s in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC") if s in fonts), "sans-serif")
    items = [("各条件等权平均", comparison["overall"])]
    items.extend((NAMES[k], comparison["by_condition"][k]) for k in comparison["protocol"]["conditions"])
    with plt.rc_context({"font.family": family, "axes.unicode_minus": False}):
        fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.8), sharey=True, sharex=True)
        extent = 6.
        margin = 1000 * comparison["protocol"]["margins"]["translation_mm"]
        total = len(comparison["protocol"]["seeds"])
        for ax, budget in zip(axes, (12, 24, 48)):
            ax.axvspan(-margin, margin, color="#e0f2e9")
            ax.axvline(0, ls="--", color="#4e625e", lw=.9)
            for i, (_, block) in enumerate(items):
                m = block[str(budget)]["translation_mm"]
                estimate = m["paired_change"]
                n = estimate["paired"]
                ax.text(1.025, i, f"{n}/{total}", transform=ax.get_yaxis_transform(), va="center",
                        color="#4e625e", fontsize=8)
                if not n:
                    continue
                mean = estimate["mean"] * 1000
                lo, hi = (x * 1000 for x in estimate["ci95"]) if n > 1 else (mean, mean)
                extent = max(extent, abs(lo), abs(hi))
                ax.errorbar(mean, i, xerr=[[mean-lo], [hi-mean]] if n > 1 else None, fmt="o",
                            ms=5, capsize=3, lw=1.7, color="#354e75",
                            mfc="#354e75" if n == total else "white")
            ax.set_xscale("symlog", linthresh=margin)
            ax.set_title(f"{budget} 拍", pad=10)
            ax.grid(axis="x", alpha=.25)
            ax.spines[["top", "right", "left"]].set_visible(False)
        axes[0].set_yticks(range(len(items)), [name for name, _ in items])
        axes[0].invert_yaxis()
        ticks = [v for v in (-10000, -1000, -100, -5, 0, 5, 100, 1000, 10000) if abs(v) < 1.2*extent]
        axes[0].set_xlim(-1.2*extent, 1.2*extent)
        axes[0].set_xticks(ticks)
        axes[0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        fig.suptitle("拍后码块质量加权对手眼平移误差的影响", fontsize=16)
        fig.supxlabel("加权减等权的平均平移误差差值（微米）", y=.12, fontsize=11)
        fig.text(.51, .025, "绿色为 ±5 微米等效区间，区间外为对数刻度。横线为 95% 配对区间。\n右侧为有效配对数，空心点只覆盖可计算的配对，单个配对不画区间。",
                 ha="center", fontsize=9)
        fig.subplots_adjust(left=.135, right=.95, bottom=.25, top=.82, wspace=.22)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=165, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plot(read(args.comparison), args.output)
