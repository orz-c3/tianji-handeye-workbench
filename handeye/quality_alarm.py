"""Assess the contrast and edge sharpness of decoded ChArUco board markers."""
import numpy as np

from experiments.marker_image_quality.model import FEATURES, marker_features
from .vision import IMAGE_SIZE, _board, board_from_corners, cv2


# Fifth percentiles on the clear development frames in marker_quality_stress/quality_alarm.json.
LOWER_BOUNDS = (0.5518439154948377, 0.28199213116615574)
FEATURE_LABELS = {"contrast": "黑白对比度偏低", "transition_sharpness": "边缘清晰度偏低"}


def measure(image, detector):
    """Measure the weakest visible regions, following the held-out image experiment."""
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.shape[:2] != IMAGE_SIZE[::-1]:
        raise ValueError("Expected a 640×480 uint8 camera frame")
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    uv, ids, quads, marker_ids = detector.detectBoard(np.ascontiguousarray(gray))
    row = dict(pnp=False, decoded=len(quads), scored_markers=None, weak_scores=None)
    if ids is None or len(ids) < 6:
        return row
    ids = ids.ravel()
    try:
        board_from_corners(_board().getChessboardCorners()[ids], uv.reshape(-1, 2), ids)
    except ValueError:
        return row
    row["pnp"] = True
    features, _ = marker_features(gray, quads, marker_ids)
    values = [v[:2] for v in features.values() if np.isfinite(v[:2]).all()]
    row["scored_markers"] = len(values)
    if values:
        row["weak_scores"] = np.quantile(values, .10, axis=0).tolist()
    return row


def low_features(scores, bounds):
    """Identify threshold violations, preserving missing measurements."""
    if scores is None:
        return None
    return [name for name, value, bound in zip(FEATURES[:2], scores, bounds, strict=True) if value < bound]


def assess_image(image):
    """Return a JSON-serializable operator advisory for a captured gray, RGB or RGBA frame."""
    row = measure(image, cv2.aruco.CharucoDetector(_board()))
    low = low_features(row["weak_scores"], LOWER_BOUNDS)
    if low is None:
        message = "未能从图像求出板位姿，无法评估码块质量。" if not row["pnp"] else "缺少可评分的码块。"
        return dict(**row, status="unavailable", low_features=[], message=message)
    if low:
        reasons = "、".join(FEATURE_LABELS[name] for name in low)
        return dict(**row, status="warning", low_features=low, message=f"码块{reasons}，请检查本拍图像。")
    return dict(**row, status="ok", low_features=[], message="码块对比度和清晰度通过检查。")
