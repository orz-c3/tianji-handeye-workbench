"""Audit the printed board footprint post-acquisition using Isaac poses and RGB.

Pass one or more paired trial directories and --csv. An optional --montage
shows an actual active camera frame near each method's median signed margin.
Nonnegative signed margin means all four outer corners lie in the image.
"""
import argparse
import csv
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from handeye.vision import BOARD_CENTER_ID, BOARD_SIZE_M, K, _board, cv2


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def board_polygon():
    w, h = BOARD_SIZE_M
    return np.array([[0., 0.], [w, 0.], [w, h], [0., h]])


def project(pose, points):
    plane = np.column_stack((points, np.zeros(len(points))))
    xyz = plane @ pose[:3, :3].T + pose[:3, 3]
    if xyz[:, 2].min() <= 0:
        raise ValueError("Expected the printed board in front of the camera")
    h = xyz @ K.T
    return h[:, :2] / h[:, 2:3]


def margins(uv, width, height):
    return np.array([min(uv[:, 0]), min(uv[:, 1]), width - 1 - max(uv[:, 0]),
                     height - 1 - max(uv[:, 1])])


@lru_cache(maxsize=1)
def detector():
    return cv2.aruco.CharucoDetector(_board())


def image_fit(gray, footprint, pose):
    board = _board()
    corners, ids, markers, marker_ids = detector().detectBoard(gray)
    n = 0 if ids is None else len(ids)
    m = 0 if marker_ids is None else len(marker_ids)
    result = dict(charuco_corners=n, aruco_markers=m, rgb_center_found=bool(n and BOARD_CENTER_ID in ids),
                  rgb_fit="", rgb_inliers="", rgb_margin_px="", rgb_full="", outline_discrepancy_px="",
                  feature_rmse_to_truth_px="")
    measurements = []
    if n:
        measurements.append(("charuco", board.getChessboardCorners()[ids.ravel(), :2], corners.reshape(-1, 2)))
    if m:
        marker_objects = dict(zip(board.getIds(), board.getObjPoints()))
        pairs = [(marker_objects[i][:, :2], pix.reshape(4, 2))
                 for i, pix in zip(marker_ids.ravel(), markers) if i in marker_objects]
        if pairs:
            points, pixels = zip(*pairs)
            measurements.append(("aruco", np.vstack(points), np.vstack(pixels)))
    for detector_name, points, pixels in measurements:
        # Eight inliers spread across at least 8% of the board constrain
        # extrapolation of its outer corners on heavily clipped / obscured views.
        if len(points) < 8:
            continue
        H, mask = cv2.findHomography(points, pixels, cv2.RANSAC, 1.5)
        if H is None:
            continue
        good = mask.ravel().astype(bool)
        if sum(good) < 8 or cv2.contourArea(cv2.convexHull(points[good])) < np.prod(BOARD_SIZE_M) * .08:
            continue
        fitted = cv2.perspectiveTransform(board_polygon()[:, None, :], H).reshape(-1, 2)
        margin = float(margins(fitted, gray.shape[1], gray.shape[0]).min())
        result.update(rgb_fit=detector_name, rgb_inliers=int(sum(good)), rgb_margin_px=round(margin, 4),
                      rgb_full=int(margin >= 0),
                      outline_discrepancy_px=round(float(np.max(np.linalg.norm(fitted-footprint, axis=1))), 4),
                      feature_rmse_to_truth_px=round(float(np.mean(np.sum(np.square(
                          project(pose, points[good]) - pixels[good]), axis=1)) ** .5), 4))
        return result
    return result


def check_frame(path, tcp, X, board):
    gray = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Unreadable frame {path}")
    height, width = gray.shape
    pose = np.linalg.solve(tcp @ X, board)
    uv = project(pose, board_polygon())
    gap = margins(uv, width, height)
    frame = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    area = cv2.contourArea(uv.astype(np.float32))
    visible_area, _ = cv2.intersectConvexConvex(uv.astype(np.float32), frame)
    out = dict(full=int(gap.min() >= 0), signed_margin_px=round(gap.min(), 4),
               projected_area_in_frame_fraction=round(float(np.clip(visible_area/area, 0, 1)), 6),
               clipped_edges="|".join(e for e, g in zip(("left", "top", "right", "bottom"), gap) if g < 0))
    out.update(image_fit(gray, uv, pose))
    out["outer_corners_uv"] = json.dumps(uv.round(3).tolist(), separators=(",", ":"))
    out["rgb_file"] = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
    return out


def audit(trial, methods):
    cfg = load(trial / "run_config.json")
    result = []
    for seed in cfg["seeds"]:
        directory = trial / "captures" / f"seed_{seed}"
        if not directory.exists():
            directory = Path(cfg["capture_root"]) / f"seed_{seed}"
        truth = load(directory / "truth.json")
        X, board = [np.array(truth[k]) for k in ("T_gripper_camera", "T_base_board")]
        manifest = load(directory / "manifest.json")
        commands = {v["id"]: v for v in manifest["views"]}
        checked = {}
        for method, folder in cfg["run_folders"][str(seed)].items():
            if methods and method not in methods:
                continue
            run = trial / folder
            actions = load(run / "actions.json")
            with (run / "curve.csv").open(encoding="utf-8-sig", newline="") as f:
                curve = list(csv.DictReader(f))
            if len(actions) != len(curve) or len(actions) != cfg["budget"]:
                raise ValueError(f"Missing attempts in {run}")
            for a, r in zip(actions, curve):
                view_id = a["id"]
                assert view_id == int(r["view_id"]) and view_id not in manifest["holdout_ids"]
                cmd = commands[view_id]
                tcp = np.array(a["T_base_gripper"])
                if "T_measured" in cmd:
                    np.testing.assert_allclose(tcp, cmd["T_measured"], atol=1e-9, rtol=0)
                path = directory / cmd["image"]
                key = (path, tcp.tobytes())
                if key not in checked:
                    checked[key] = check_frame(path, tcp, X, board)
                result.append(dict(trial=trial.name, seed=seed, method=method, attempt=int(r["attempt"]),
                                   view_id=view_id, phase=r["selection_phase"], valid=int(r["success"]=="True"),
                                   **checked[key]))
    return result


def annotated_image(row):
    image = Image.open(ROOT / row["rgb_file"]).convert("RGB")
    outline = [tuple(x) for x in json.loads(row["outer_corners_uv"])]
    color = (29, 224, 174) if int(row["full"]) else (255, 153, 65)
    ImageDraw.Draw(image).line([*outline, outline[0]], fill=color, width=3)
    return image


def montage(rows, path, before=None):
    groups = defaultdict(list)
    for r in rows:
        if r["phase"] not in ("bootstrap", "geometric_bootstrap"):
            groups[r["method"]].append(r)
    selections = []
    for method, group in groups.items():
        if before is None:
            ordered = sorted(group, key=lambda r:r["signed_margin_px"])
            selections.append(("", ordered[len(ordered)//2]))
        else:
            # A directly paired example chosen in advance: first requested
            # seed, attempt eight (an early active checkpoint in both trials).
            selected = next(r for r in group if r["seed"]==group[0]["seed"] and r["attempt"]==8)
            key = (method, selected["seed"], selected["attempt"])
            selections.extend([("原版", before[key]), ("整板限制", selected)])
    columns = 2
    w, h = 480, 415
    canvas = Image.new("RGB", (w*columns, h*((len(selections)+columns-1)//columns)+42), (246,247,248))
    draw = ImageDraw.Draw(canvas)
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    font = ImageFont.truetype(str(font_path), 17) if font_path.exists() else ImageFont.load_default(size=17)
    title = ("腕部 RGB 图像 · 边框为标定板的投影外轮廓 · 每组取主动阶段边距中位数附近的一拍"
             if before is None else "同一轮第 8 拍 · 左列为原版，右列为开启整板限制 · 边框为标定板的投影外轮廓")
    draw.text((8, 8), title, font=font, fill="black")
    for index, (label, row) in enumerate(selections):
        image = annotated_image(row)
        x, y = index % columns * w, index // columns * h + 42
        draw.text((x+8, y), f"{label} {row['method']}  ·  种子 {row['seed']}  ·  第 {row['attempt']} 拍", fill="black", font=font)
        draw.text((x+8, y+23), f"最小边距 {row['signed_margin_px']:+.1f} px     在画面内的板面投影面积 {row['projected_area_in_frame_fraction']:.0%}",
                  fill="black", font=font)
        canvas.paste(image.resize((w, 360), Image.Resampling.LANCZOS), (x,y+50))
    canvas.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trials", type=Path, nargs="+")
    p.add_argument("--methods", nargs="+")
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--montage", type=Path)
    p.add_argument("--before-trial", type=Path, help="Original paired trial to show next to the new trial")
    p.add_argument("--paired-montage", type=Path)
    args = p.parse_args()
    rows = [row for path in args.trials for row in audit(path.resolve(), args.methods)]
    if not rows:
        raise ValueError("No matching attempts")
    args.csv.parent.mkdir(exist_ok=True, parents=True)
    with args.csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if args.montage:
        montage(rows, args.montage)
    if args.paired_montage:
        if args.before_trial is None:
            p.error("--paired-montage needs --before-trial")
        prior = audit(args.before_trial.resolve(), args.methods)
        montage(rows, args.paired_montage, {(r["method"], r["seed"], r["attempt"]): r for r in prior})
    groups = defaultdict(list)
    for r in rows:
        groups[r["trial"], r["method"]].append(r)
    for key, group in groups.items():
        fitted = [r for r in group if r["rgb_fit"]]
        agreed = sum(r["rgb_full"] == r["full"] for r in fitted)
        print(*key, "full", sum(r["full"] for r in group), "/", len(group), "image-fit agreement", agreed, "/", len(fitted))


if __name__ == "__main__":
    main()
