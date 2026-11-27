"""Frozen, empirical ChArUco observation quality for active RGB-D calibration.

Refit from independent historical Isaac acquisitions with
`python -m handeye.crv_quality`. No test frame, simulator truth or target
photograph is needed for a planning-time prediction.
"""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .vision import BOARD_CENTER_ID, IMAGE_SIZE, K, SQUARE_M, _board, cv2, detect_corners


MODEL = Path(__file__).with_name("crv_quality_model.json")
ROOT = MODEL.parents[1]
ARCHIVES = (
    "20261126_175700_490304",  # Three complete original CRV comparisons.
    "20261126_181142_638248", "20261126_181859_563380", "20261126_183703_040702",
    "20261126_123729_960025",  # Ten independent fixed-grid acquisitions.
    "20261126_180721_016274",  # Ten sets of variable-orientation DVQF and grid frames.
)
FEATURE_NAMES = ("marker_short_side_px", "marker_border_margin_px", "tilt_deg")


@lru_cache(maxsize=1)
def _neighbour_offsets():
    board = _board()
    centre = board.getChessboardCorners()[BOARD_CENTER_ID]
    markers = np.asarray(board.getObjPoints(), dtype=float)
    distance = np.linalg.norm(markers.mean(axis=1) - centre, axis=1)
    return markers[distance < SQUARE_M] - centre


def _features(pixel_uv, corrected_depth, rotation, intrinsics):
    """Project both printed markers adjacent to intersection 17 (eight vertices)."""
    centre = corrected_depth * np.linalg.solve(intrinsics, [*pixel_uv, 1.])
    vertices = _neighbour_offsets() @ rotation.T + centre
    if not np.isfinite(vertices).all() or np.min(vertices[..., 2]) <= 0:
        raise ValueError("Adjacent marker projection crosses the camera plane")
    h = vertices @ intrinsics.T
    uv = h[..., :2] / h[..., 2, None]
    side = np.linalg.norm(uv - np.roll(uv, 1, axis=1), axis=2).min()
    margin = np.min(np.minimum(uv, np.asarray(IMAGE_SIZE) - 1 - uv))
    tilt = np.rad2deg(np.arccos(np.clip(abs(rotation[2, 2]), 0., 1.)))
    return np.array([side, margin, tilt])


@lru_cache(maxsize=8)
def _load(path):
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    classifier, noise = model["probability"], model["pixel_covariance"]
    if model["version"] != 1 or tuple(model["features"]) != FEATURE_NAMES:
        raise ValueError(f"Unsupported CRV quality model {path}")
    return (np.asarray(classifier["mean"]), np.asarray(classifier["scale"]),
            np.asarray(classifier["coefficients"]), np.asarray(noise["features"]),
            np.asarray(noise["scatter_px2"]), np.asarray(noise["degrees_of_freedom"]),
            np.asarray(noise["bandwidth"]), np.asarray(noise["pooled_px2"]),
            noise["prior_dof"], noise["min_variance_px2"])


def predict_quality(pixel_uv, corrected_depth, R_camera_board, K, *, model_path=None):
    """Return P(valid RGB-D frame), conditional pixel covariance, and projected geometry."""
    (mean, scale, beta, locations, scatter, dof, bandwidth, pooled,
     prior, floor) = _load(model_path or MODEL)
    x = _features(pixel_uv, corrected_depth, R_camera_board, K)
    p = float(expit(beta[0] + ((x - mean) / scale) @ beta[1:]))
    # Kernel pooling is in feature space; each repeat group contributes its
    # within-pose scatter and degrees of freedom. Sparse regions shrink to pooled.
    weights = np.exp(-0.5 * np.sum(np.square((locations - x) / bandwidth), axis=1))
    covariance = (weights @ scatter + prior * pooled) / (weights @ dof + prior)
    matrix = np.array([[covariance[0] + floor, covariance[1]],
                       [covariance[1], covariance[2] + floor]])
    return p, matrix, dict(zip(FEATURE_NAMES, map(float, x)))


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _load_training(trials):
    # A single training-only calibration supplies the projection common to all
    # captures, including failed detections. Use fitted X/Y, never simulator truth.
    cfg = _read(trials[0] / "run_config.json")
    reference_path = trials[0] / cfg["run_folders"][str(cfg["seeds"][0])]["cvg25_grid"] / "summary.json"
    reference = _read(reference_path)
    X, Y = np.array(reference["T_gripper_camera"]), np.array(reference["T_base_board"])
    seen, rows, sources = set(), [], []
    excluded = Counter()
    for trial in trials:
        cfg = _read(trial / "run_config.json")
        if cfg["backend"] != "isaac-live" or cfg["status"] != "completed":
            raise ValueError(f"Expected completed original captures in {trial}")
        for seed in cfg["seeds"]:
            directory = trial / "captures" / f"seed_{seed}"
            path = directory / "manifest.json"
            manifest = _read(path)
            ref = np.array(manifest["reference_point_base"])
            fingerprints = sha256()
            count = 0
            for v in manifest["views"]:
                if "image" not in v or v["id"] in manifest["holdout_ids"]:
                    continue
                if v.get("role", "grid") not in ("grid", "dvqf", "observation"):
                    continue
                rgb = (directory / v["image"]).read_bytes()
                rgb_hash = sha256(rgb).digest()
                depth_path = directory / v["depth"]
                depth_hash = sha256(depth_path.read_bytes()).digest()
                fingerprints.update(rgb_hash + depth_hash)
                if (rgb_hash, depth_hash) in seen:
                    excluded["identical_rgb_and_depth"] += 1
                    continue
                seen.add((rgb_hash, depth_hash))
                pose = np.asarray(v.get("T_measured", v["T_base_gripper"]))
                camera = pose @ X
                centre = camera[:3, :3].T @ (ref - camera[:3, 3])
                if centre[2] <= 0:
                    excluded["behind_camera"] += 1
                    continue
                projected = (K @ centre)[:2] / centre[2]
                features = _features(projected, centre[2], camera[:3, :3].T @ Y[:3, :3], K)
                bgr = cv2.imdecode(np.frombuffer(rgb, np.uint8), cv2.IMREAD_COLOR)
                _, pixels, ids = detect_corners(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                found = pixels[ids == BOARD_CENTER_ID]
                error = None
                if len(found):
                    u, w = np.rint(found[0]).astype(int)
                    if 0 <= u < IMAGE_SIZE[0] and 0 <= w < IMAGE_SIZE[1]:
                        depth = np.load(depth_path, mmap_mode="r")[w, u]
                        if np.isfinite(depth) and depth > 0:
                            error = found[0] - projected
                rows.append((features, error, pose, trial.name))
                count += 1
            sources.append(dict(trial=trial.name, seed=seed, observations=count,
                                manifest_sha256=sha256(path.read_bytes()).hexdigest(),
                                rgb_depth_digest=fingerprints.hexdigest()))
        print(f"Historical fitting data: {trial.name}, {len(rows)} distinct observations so far", flush=True)
    return rows, dict(source_paths=[p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)
                                    for p in trials], sources=sources, excluded=dict(excluded),
                      reference_fit=str(reference_path.relative_to(ROOT)) if reference_path.is_relative_to(ROOT)
                      else str(reference_path), reference_sha256=sha256(reference_path.read_bytes()).hexdigest())


def _logistic(x, labels):
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), [1., 5., 1.])
    design = np.column_stack([np.ones(len(x)), (x - mean) / scale])

    def objective(beta):
        logits = design @ beta
        loss = np.sum(np.logaddexp(0., logits) - labels * logits) + .5 * np.sum(beta[1:] ** 2)
        gradient = design.T @ (expit(logits) - labels) + np.r_[0., beta[1:]]
        return loss, gradient

    fit = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise ValueError(f"Failed to fit detection probability: {fit.message}")
    return mean, scale, fit.x


def _repeat_scatter(rows):
    valid = [(x, e, pose) for x, e, pose, _ in rows if e is not None]
    pos = np.stack([pose[:3, 3] for _, _, pose in valid])
    rot = Rotation.from_matrix(np.stack([pose[:3, :3] for _, _, pose in valid]))
    positions = cKDTree(pos)
    assigned = np.zeros(len(pos), dtype=bool)
    features, scatters, dofs = [], [], []
    # Near repeats differ by at most 1 mm and 0.25 degrees from the anchor.
    # The observed minus projected pixel removes the predicted small pose change.
    for i in range(len(valid)):
        if assigned[i]:
            continue
        nearby = np.asarray(positions.query_ball_point(pos[i], .001))
        nearby = nearby[~assigned[nearby]]
        delta = (rot[i].inv() * rot[nearby]).magnitude()
        indices = np.sort(nearby[delta <= np.deg2rad(.25)])
        assigned[indices] = True
        if len(indices) < 2:
            continue
        errors = np.stack([valid[j][1] for j in indices])
        errors -= errors.mean(axis=0)
        scatter = errors.T @ errors
        scatters.append([scatter[0, 0], scatter[0, 1], scatter[1, 1]])
        features.append(np.mean([valid[j][0] for j in indices], axis=0))
        dofs.append(len(indices) - 1)
    if not dofs:
        raise ValueError("Pixel noise fitting requires repeated successful captures")
    return dict(features=np.round(features, 7).tolist(), scatter_px2=np.round(scatters, 9).tolist(),
                degrees_of_freedom=dofs, pooled_px2=(np.sum(scatters, axis=0) / sum(dofs)).tolist(),
                bandwidth=[2.5, 45., 8.], prior_dof=12, min_variance_px2=0.02 ** 2,
                matched_observations=sum(dofs) + len(dofs), repeat_groups=len(dofs),
                position_radius_m=0.001, rotation_radius_deg=0.25)


def fit_model(trials):
    rows, training = _load_training(trials)
    x = np.stack([r[0] for r in rows])
    labels = np.array([r[1] is not None for r in rows], dtype=float)
    mean, scale, coefficients = _logistic(x, labels)
    # Prediction quality on each entire historical run, fitted on the other runs.
    trials_per_row = np.array([r[3] for r in rows])
    oof = np.full(len(rows), np.nan)
    baseline = oof.copy()
    if len(set(trials_per_row)) > 1:
        for trial in set(trials_per_row):
            test = trials_per_row == trial
            a, b, beta = _logistic(x[~test], labels[~test])
            oof[test] = expit(beta[0] + (x[test] - a) / b @ beta[1:])
            baseline[test] = labels[~test].mean()
    training.update(attempts=len(rows), successful=int(sum(labels)),
                    feature_min=x.min(axis=0).tolist(), feature_max=x.max(axis=0).tolist(),
                    leave_one_trial_out_brier=float(np.mean((oof-labels)**2)) if np.isfinite(oof).all() else None,
                    constant_rate_brier=float(np.mean((baseline-labels)**2)) if np.isfinite(oof).all() else None)
    return dict(version=1, features=FEATURE_NAMES, probability=dict(mean=mean.tolist(), scale=scale.tolist(),
                coefficients=coefficients.tolist(), standardized_slope_l2=1.0), pixel_covariance=_repeat_scatter(rows),
                training=training,
                limitations=["Simulator-specific detector and rendering conditions.",
                             "Repeat scatter estimates precision conditional on success; systematic pixel bias is unmeasured.",
                             "Sparse repeat neighbourhoods shrink to pooled pixel covariance."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-trials", type=Path, nargs="+",
                        default=[ROOT / "results/tianji/paired" / name for name in ARCHIVES])
    parser.add_argument("--output", type=Path, default=MODEL)
    args = parser.parse_args()
    result = fit_model([directory.resolve() for directory in args.training_trials])
    args.output.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
                           encoding="utf-8")
    print(f"FROZEN_MODEL {args.output} sha256={sha256(args.output.read_bytes()).hexdigest()}")
