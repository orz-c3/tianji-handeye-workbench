"""Frozen multi-corner ChArUco quality from independent historical RGB images.

Rebuild with python -m experiments.board_factorial.quality. Only the training
command reads images. Both predictions use the current projected geometry.
"""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from handeye.vision import BOARD_SIZE_M, IMAGE_SIZE, K as INTRINSICS, MARKER_M, _board


ROOT = Path(__file__).resolve().parents[2]
MODEL = Path(__file__).with_name("quality_model.json")
SOURCES = (
    "datasets/tianji_method_comparison",
    "results/tianji/paired/20261126_180721_016274/captures",
    "results/tianji/paired/20261127_094956_001707/captures",
)
TRAINING = {7, 19, 42, 71, 101, 137, 256, 151, 241}
VALIDATION = {401, 731, 2023, 389, 503}
FEATURES = ["visible_corner_fraction", "log_projected_marker_short_axis",
            "cos_view_incidence", "centre_radius_normalized"]


@lru_cache(maxsize=1)
def _points():
    return _board().getChessboardCorners().astype(float)


def _features(poses, K):
    poses = np.asarray(poses, dtype=float).reshape(-1, 4, 4)
    R, t = poses[:, :3, :3], poses[:, :3, 3]
    points = _points() @ R.transpose(0, 2, 1) + t[:, None, :]
    uvw = points @ K.T
    uv = uvw[:, :, :2] / np.maximum(uvw[:, :, 2:], 1e-6)
    visible = ((points[:, :, 2] > 0) & np.all(uv >= 4, axis=2)
               & np.all(uv <= np.asarray(IMAGE_SIZE) - 5, axis=2)).sum(axis=1)
    centre = R @ np.r_[np.asarray(BOARD_SIZE_M) / 2, 0.] + t
    depth = np.maximum(centre[:, 2], 1e-6)
    projected = (centre @ K.T)[:, :2] / depth[:, None]
    jac = (K[:2] - projected[:, :, None] * K[2]) / depth[:, None, None]
    marker_px = np.linalg.svd(jac @ R[:, :, :2], compute_uv=False)[:, -1] * MARKER_M
    incidence = np.sum(centre * R[:, :, 2], axis=1) / np.maximum(np.linalg.norm(centre, axis=1), 1e-6)
    radius = np.linalg.norm((projected - K[:2, 2]) / (np.array(IMAGE_SIZE) / 2), axis=1)
    return np.column_stack((visible / len(_points()), np.log(np.maximum(marker_px, .1)), incidence, radius)), visible


def decode_model(raw):
    model = json.loads(raw)
    if model["features"] != FEATURES:
        raise ValueError("Unexpected frozen multi-corner quality model features")
    return model


@lru_cache(maxsize=1)
def _model():
    return decode_model(MODEL.read_bytes())


def _estimates(features, model):
    normal = np.clip((features - model["mean"]) / model["scale"], -4., 4.)
    design = np.column_stack((np.ones(len(normal)), normal))
    return tuple(expit(design @ model[name]) for name in ("valid_coefficients", "fraction_coefficients"))


def predict(camera_board, K, *, model=None):
    """Predict P(PnP succeeds) and detected/visible corner fraction given success."""
    features, _ = _features(camera_board, K)
    valid, fraction = _estimates(features, _model() if model is None else model)
    if np.asarray(camera_board).ndim == 2:
        return float(valid[0]), float(fraction[0])
    return valid, fraction


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _historical_rows():
    from handeye.vision import board_from_corners, cv2, detect_corners

    reference = ROOT / "results/tianji/paired/20261126_175700_490304"
    cfg = _read(reference / "run_config.json")
    ref_path = reference / cfg["run_folders"]["7"]["cvg25_grid"] / "summary.json"
    calibration = _read(ref_path)
    X, Y = (np.array(calibration[k]) for k in ("T_gripper_camera", "T_base_board"))
    seen, rows = set(), []
    for source in SOURCES:
        for mfile in sorted((ROOT / source).glob("seed_*/manifest.json")):
            manifest = _read(mfile)
            seed = manifest["seed"]
            if seed not in TRAINING | VALIDATION:
                continue
            for row in manifest["views"]:
                if "image" not in row or row["id"] in manifest["holdout_ids"]:
                    continue
                data = (mfile.parent / row["image"]).read_bytes()
                fingerprint = sha256(data).digest()
                if fingerprint in seen:
                    continue
                seen.add(fingerprint)
                tcp = np.asarray(row.get("T_measured", row["T_base_gripper"]))
                cam = np.linalg.solve(tcp @ X, Y)
                features, visible = _features(cam, INTRINSICS)
                gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                rgb = cv2.cvtColor(gray, cv2.COLOR_BGR2RGB)
                obj, uv, ids = detect_corners(rgb)
                try:
                    board_from_corners(obj, uv, ids)
                    valid = True
                except ValueError:
                    valid = False
                rows.append((seed, features[0], valid, min(len(ids) / max(visible[0], 1), 1.)))
    return rows, ref_path.relative_to(ROOT).as_posix()


def _coefficients(design, labels):
    def objective(b):
        logits = design @ b
        ridge = 2.
        loss = (np.logaddexp(0, logits) - labels * logits).sum() + .5 * ridge * (b[1:] @ b[1:])
        return loss, design.T @ (expit(logits) - labels) + ridge * np.r_[0., b[1:]]

    fit = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x.tolist()


def fit_model():
    rows, calibration = _historical_rows()
    train = np.array([seed in TRAINING for seed, *_ in rows])
    features = np.array([row[1] for row in rows])
    success = np.array([row[2] for row in rows])
    fraction = np.array([row[3] for row in rows])
    mean, scale = features[train].mean(axis=0), np.maximum(features[train].std(axis=0), .01)
    design = np.column_stack((np.ones(len(rows)), np.clip((features - mean) / scale, -4., 4.)))
    good = train & success
    model = dict(features=FEATURES, mean=mean.tolist(), scale=scale.tolist(),
                 valid_coefficients=_coefficients(design[train], success[train]),
                 fraction_coefficients=_coefficients(design[good], fraction[good]),
                 training_seeds=sorted(TRAINING), validation_seeds=sorted(VALIDATION),
                 sources=SOURCES, historical_camera_board_fit=calibration, training_rgb_images=int(train.sum()),
                 training_pnp_valid=int(good.sum()), opencv_pnp="IPPE + refineLM; at least six non-collinear corners")
    predicted = _estimates(features, model)
    diagnostics = {}
    for name, real, prediction, retained, key in (
            ("pnp_probability", success, predicted[0], np.ones(len(rows), bool), "valid_coefficients"),
            ("corner_fraction_when_valid", fraction, predicted[1], success, "fraction_coefficients")):
        held = ~train & retained
        reference = float(real[train & retained].mean())
        mse = float(np.mean((prediction[held] - real[held]) ** 2))
        null_mse = float(np.mean((reference - real[held]) ** 2))
        use_constant = mse > null_mse
        if use_constant:
            model[key] = [float(logit(np.clip(reference, 1e-6, 1-1e-6))), *np.zeros(len(FEATURES))]
        diagnostics[name] = dict(held_images=int(held.sum()), actual_mean=float(real[held].mean()),
                                 training_mean=reference, validation_mse=mse, constant_mse=null_mse,
                                 used_training_mean=use_constant)
    model["independent_seed_validation"] = diagnostics
    MODEL.write_text(json.dumps(model, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(model, indent=2))


if __name__ == "__main__":
    fit_model()
