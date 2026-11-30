"""Historical held-out depth-reference comparison for saved workbench runs."""
from pathlib import Path

import numpy as np

from .depth_plane import _pose, fit_planes, read_plane_observations
from .vision import pose_error


def _rank(checkpoints, reference, rows, prefix):
    best = dict(translation=None, rotation=None)
    for c, row in zip(checkpoints, rows, strict=True):
        translation, rotation = pose_error(c["T_gripper_camera"], reference)
        row[prefix+"_translation_mm"], row[prefix+"_rotation_deg"] = translation, rotation
        item = dict(attempt=row["attempt"], view_id=row["view_id"], translation_mm=translation,
                    rotation_deg=rotation, T_gripper_camera=np.asarray(c["T_gripper_camera"]).tolist())
        for component, key in (("translation", "translation_mm"), ("rotation", "rotation_deg")):
            if best[component] is None or (item[key], item["attempt"]) < (best[component][key], best[component]["attempt"]):
                best[component] = item
    return best


def evaluate_depth_validation(validation, checkpoints, root, *, truth=None):
    """Score updated cumulative fits on held-out stationary RGB-D poses; attach optional oracle scores last."""
    root = Path(root).resolve()
    frames = validation.get("frames", [])
    candidates = []
    for c in checkpoints:
        if c.get("fit_updated", True):
            try:
                _pose(c.get("T_gripper_camera"))
            except (TypeError, ValueError):
                continue
            candidates.append(c)
    rows = [dict(attempt=c["attempt"], view_id=c.get("view_id"), estimated_translation_mm=None,
                 estimated_rotation_deg=None, truth_translation_mm=None, truth_rotation_deg=None) for c in candidates]
    result = dict(status="unavailable", reason="", valid_views=0, requested_views=len(frames), depth_scale=None,
                  T_gripper_camera_reference=None, recommendations=dict(translation=None, rotation=None), oracle=None,
                  geometry=None, views=[], checkpoints=rows,
                  limitation="逐像素平均可降低随机深度波动；逐视角持续距离偏置仍会影响平移与旋转估计。")
    try:
        planes, result["views"] = read_plane_observations(validation, root)
        result["valid_views"] = len(planes)
        transform, scale, diagnostics = fit_planes(planes)
        result.update(T_gripper_camera_reference=transform.tolist(), depth_scale=scale, geometry=diagnostics)
        if not candidates:
            raise ValueError("没有可评分的成功标定解")
        result.update(status="ok", recommendations=_rank(candidates, transform, rows, "estimated"))
    except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
        result["reason"] = str(exc)
    if truth is not None:
        result["oracle"] = _rank(candidates, _pose(truth), rows, "truth")
    return result
