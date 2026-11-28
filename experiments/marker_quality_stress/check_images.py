"""Recheck visual stress strength on independent historical Isaac images."""
import argparse
from pathlib import Path

import numpy as np

from experiments.board_factorial.generalization_scene import SCENARIOS
from experiments.board_factorial.run import read, rgb, write
from handeye.vision import _board, board_from_corners, cv2
from .conditions import CONDITIONS, SEVERE, degrade


def frames(source, scene, seed):
    directory = source / scene / f"seed_{seed}"
    truth = read(directory.parent / "truth.json")
    camera, board = (np.asarray(truth[k]) for k in ("T_gripper_camera", "T_base_board"))
    for row in read(directory / "baseline/run.json")["rows"][:12]:
        prefix = directory / "frames" / row["frame"]
        tcp = np.asarray(read(prefix.with_suffix(".json"))["T_measured"])
        yield row, rgb(prefix.with_suffix(".png")), np.linalg.solve(tcp @ camera, board)


def inspect(image, detector):
    uv, ids, markers, _ = detector.detectBoard(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
    n = 0 if ids is None else len(ids)
    valid = False
    if n >= 6:
        ids = ids.ravel()
        try:
            board_from_corners(_board().getChessboardCorners()[ids], uv.reshape(-1, 2), ids)
            valid = True
        except ValueError:
            pass
    return dict(pnp=valid, decoded=len(markers), corners=n)


def check(source, scenes, seeds):
    detector = cv2.aruco.CharucoDetector(_board())
    rows = {name: [] for name in (*CONDITIONS, SEVERE)}
    for scene in scenes:
        for seed in seeds:
            for row, image, pose in frames(source, scene, seed):
                for condition, samples in rows.items():
                    observation = inspect(degrade(image, pose, condition, seed), detector)
                    samples.append(dict(scene=scene, seed=seed, shot=row["attempt"], source_frame=row["frame"],
                                        **observation))
    summary = {c: dict(images=len(samples), **{k: sum(v[k] for v in samples)
                                             for k in ("pnp", "decoded", "corners")})
               for c, samples in rows.items()}
    return dict(seeds=seeds, scenes=scenes, totals=summary, rows=rows)


def illustration(source, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt, font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC") if f in names), "sans-serif")
    data = list(frames(source, "baseline", 1831))
    # Choose a wide board from the twelve captures for illustration only.
    detector = cv2.aruco.CharucoDetector(_board())
    item, image, pose = max(data, key=lambda v: inspect(v[1], detector)["decoded"])
    labels = ("清晰原图", "空间变化失焦", "方向拖影", "印刷褪色", "印刷形变", "组合缺陷")
    with plt.rc_context({"font.family": font}):
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.9))
        for ax, cond, label in zip(axes.flat, CONDITIONS, labels):
            result = degrade(image, pose, cond, 1831)
            counts = inspect(result, detector)
            ax.imshow(result)
            ax.set_title(f"{label}　{counts['decoded']} 个码 · {counts['corners']} 个角点", fontsize=11)
            ax.set_axis_off()
        fig.subplots_adjust(left=.01, right=.99, top=.94, bottom=.045, hspace=.14, wspace=.035)
        fig.text(.5, .01, f"同一张原始腕部图像 · 原台架 · 种子 1831 · 第 {item['attempt']} 拍",
                 ha="center", fontsize=10)
        fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=.1)
        plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("results/tianji/marker_image_quality/paired"))
    cli.add_argument("--output", type=Path, default=Path("benchmarks/tianji/marker_quality_stress"))
    args = cli.parse_args()
    result = dict(source=str(args.source),
                  historical_development=check(args.source, ["baseline"], [1801, 1811, 1823]),
                  independent_check=check(args.source, list(SCENARIOS), [1831, 1847, 1861]))
    write(args.output / "image_only.json", result)
    illustration(args.source, args.output / "退化图像对照.png")
