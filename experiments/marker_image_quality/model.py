"""Estimate corner precision from the actual pixel pattern of two adjacent decoded ArUcos."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

from experiments.board_factorial.quality import ROOT, SOURCES, TRAINING, VALIDATION
from experiments.marker_quality.model import geometry
from handeye.vision import K, _board, cv2

MODEL = Path(__file__).with_name("quality_model.json")
FEATURES = ["contrast", "transition_sharpness", "weak_payload_margin", "payload_mismatch_fraction"]
CELL = 8
SIZE = 6 * CELL  # 4 x 4 payload with a one-cell black border
DEST = np.float32([[-.5, -.5], [SIZE-.5, -.5], [SIZE-.5, SIZE-.5], [-.5, SIZE-.5]])


@lru_cache(maxsize=1)
def templates():
    dictionary = _board().getDictionary()
    return {marker: cv2.aruco.generateImageMarker(dictionary, marker, 6).astype(bool)
            for marker in geometry()[1]}


def marker_features(gray, quads, ids):
    """Rectify in the ordering delivered by the decoder and sample the known code."""
    if ids is None or not len(ids):
        return {}, 0
    known = templates()
    by_id = {int(i): q.reshape(4, 2) for i, q in zip(ids.ravel(), quads, strict=True) if i in known}
    if not by_id:
        return {}, 0
    patches = np.stack([cv2.warpPerspective(gray, cv2.getPerspectiveTransform(q, DEST), (SIZE, SIZE),
                                             flags=cv2.INTER_LINEAR) for q in by_id.values()]).astype(float) / 255.
    bits = np.stack([known[i] for i in by_id])
    cells = patches.reshape(-1, 6, CELL, 6, CELL)
    intensity = cells[:, :, 2:6, :, 2:6].mean(axis=(2, 4))
    white = (intensity * bits).sum(axis=(1, 2)) / bits.sum(axis=(1, 2))
    black = (intensity * ~bits).sum(axis=(1, 2)) / (~bits).sum(axis=(1, 2))
    contrast = white - black
    normalized = (intensity - (white + black)[:, None, None] / 2) / np.maximum(contrast[:, None, None], 1/255.)
    signed = (normalized * np.where(bits, 1., -1.))[:, 1:5, 1:5].reshape(-1, 16)
    disagreements = (signed <= 0).sum(axis=1)
    # Across each white/black transition, sample two bands, one on either side
    # of the boundary. Keep the inside half of each cell along the tangent.
    horizontal = cells[:, :, 2:6, 1:, 0:2].mean(axis=(2, 4)) - cells[:, :, 2:6, :-1, -2:].mean(axis=(2, 4))
    vertical = cells[:, 1:, 0:2, :, 2:6].mean(axis=(2, 4)) - cells[:, :-1, -2:, :, 2:6].mean(axis=(2, 4))
    dx = np.diff(bits.astype(float), axis=2)
    dy = np.diff(bits.astype(float), axis=1)
    sharp = ((horizontal * dx + 0.).sum(axis=(1, 2)) + (vertical * dy).sum(axis=(1, 2)))
    sharp /= (abs(dx).sum(axis=(1, 2)) + abs(dy).sum(axis=(1, 2))) * np.maximum(contrast, 1/255.)
    features = np.column_stack((contrast, sharp, np.quantile(signed, .1, axis=1), disagreements / 16))
    return dict(zip(by_id, features, strict=True)), int(disagreements.sum())


def observed_features(gray, quads, marker_ids, corner_ids):
    measured, bit_errors = marker_features(gray, quads, marker_ids)
    _, board_ids, neighbors = geometry()
    values = np.full((len(corner_ids), len(FEATURES)), np.nan)
    for i, pair in enumerate(neighbors[np.asarray(corner_ids, dtype=int).ravel()]):
        a, b = (measured.get(board_ids[j]) for j in pair)
        if a is not None and b is not None:
            values[i] = (a + b) / 2
    return values, dict(decoded_markers=len(measured), payload_bit_mismatches=bit_errors,
                        markers_with_bit_mismatch=sum(bool(f[-1]) for f in measured.values()),
                        measured_corners=int(np.isfinite(values).all(axis=1).sum()))


@lru_cache(maxsize=1)
def _model():
    model = json.loads(MODEL.read_text(encoding="utf8"))
    if model["features"] != FEATURES:
        raise ValueError("Unexpected marker image-quality features")
    return model


def _weights(values, model):
    valid = np.isfinite(values).all(axis=1)
    weights = np.ones(len(values))
    z = np.clip((values[valid] - model["mean"]) / model["scale"], -4., 4.)
    log_ratio = np.clip(model["intercept"] + z @ model["coefficients"], -np.log(4.), np.log(4.))
    weights[valid] = np.exp(-log_ratio)
    return weights


def corner_weights(rgb, corner_ids):
    """Relative inverse variances ordered exactly like the supplied detected corner IDs."""
    gray = rgb if rgb.ndim == 2 else cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, _, quads, ids = cv2.aruco.CharucoDetector(_board()).detectBoard(np.ascontiguousarray(gray))
    values, diagnostics = observed_features(gray, quads, ids, corner_ids)
    return _weights(values, _model()), diagnostics


def orientation_check():
    dictionary = _board().getDictionary()
    detector = cv2.aruco.ArucoDetector(dictionary)
    checks = 0
    for marker in geometry()[1]:
        patch = cv2.aruco.generateImageMarker(dictionary, marker, 96)
        for k in range(4):
            gray = np.pad(np.rot90(patch, k), 24, constant_values=255)
            corners, ids, _ = detector.detectMarkers(gray)
            result, errors = marker_features(gray, corners, ids)
            if list(result) != [marker] or errors != 0 or result[marker][2] < .45:
                raise ValueError(f"Marker template orientation mismatch at ID {marker}, rotation {k}")
            checks += 1
    return checks


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _historical_samples():
    ref = _board().getChessboardCorners().astype(float)
    detector = cv2.aruco.CharucoDetector(_board())
    features, squared, seed_per_corner = [], [], []
    seen = set()
    diagnostics = {}
    for source in SOURCES:
        for mfile in sorted((ROOT / source).glob("seed_*/manifest.json")):
            manifest = _read(mfile)
            seed = manifest["seed"]
            if seed not in TRAINING | VALIDATION:
                continue
            truth = _read(mfile.parent / "truth.json")
            X, Y = (np.asarray(truth[k]) for k in ("T_gripper_camera", "T_base_board"))
            report = diagnostics.setdefault(seed, dict(images=0, decoded_markers=0, payload_bit_mismatches=0,
                                                       markers_with_bit_mismatch=0, measured_corners=0))
            for row in manifest["views"]:
                if row["id"] in manifest["holdout_ids"] or "image" not in row:
                    continue
                data = (mfile.parent / row["image"]).read_bytes()
                digest = sha256(data).digest()
                if digest in seen:
                    continue
                seen.add(digest)
                bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                uv, ids, quads, marker_ids = detector.detectBoard(gray)
                ids = np.empty(0, dtype=int) if ids is None else ids.ravel()
                x, measured = observed_features(gray, quads, marker_ids, ids)
                report["images"] += 1
                for key, count in measured.items():
                    report[key] += count
                if not len(ids):
                    continue
                tcp = np.asarray(row.get("T_measured", row["T_base_gripper"]))
                pose = np.linalg.solve(tcp @ X, Y)
                xyz = ref[ids] @ pose[:3, :3].T + pose[:3, 3]
                h = xyz @ K.T
                residual = uv.reshape(-1, 2) - h[:, :2] / h[:, 2:]
                features.append(x)
                squared.extend((residual ** 2).sum(axis=1))
                seed_per_corner.extend([seed] * len(ids))
    return np.vstack(features), np.asarray(squared), np.asarray(seed_per_corner), diagnostics


def fit():
    checks = orientation_check()
    x, error, seeds, counts = _historical_samples()
    train = np.isin(seeds, list(TRAINING)) & np.isfinite(x).all(axis=1)
    mean, scale = x[train].mean(axis=0), np.maximum(x[train].std(axis=0), .01)
    z = np.clip((x[train] - mean) / scale, -4., 4.)
    design = np.column_stack((np.ones(len(z)), z))
    mse = error[train].mean()
    ratio = error[train] / mse

    def objective(beta):
        # Isotropic Gaussian likelihood for the two image coordinates.
        log_variance = design @ beta
        standardized = ratio * np.exp(-log_variance)
        ridge = .01
        loss = np.mean(log_variance + standardized) + ridge * (beta[1:] @ beta[1:])
        grad = design.T @ (1 - standardized) / len(ratio)
        grad[1:] += 2 * ridge * beta[1:]
        return loss, grad

    coeff = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not coeff.success:
        raise RuntimeError(coeff.message)
    model = dict(features=FEATURES, mean=mean.tolist(), scale=scale.tolist(), intercept=float(coeff.x[0]),
                 coefficients=coeff.x[1:].tolist(), reference_radial_mse_px2=float(mse),
                 weight_bounds=[.25, 4.], ridge=.01, sources=SOURCES, training_seeds=sorted(TRAINING),
                 validation_seeds=sorted(VALIDATION), all_image_counts_by_seed=counts,
                 label="squared radial deviation from projection of simulator truth and wrist pose",
                 rotation_sanity_cases=checks, opencv=cv2.__version__)

    def summarize(mask):
        weights = _weights(x[mask], model)
        y = error[mask]
        # NLL with the same additive constant dropped in both arms.
        nll = np.mean(np.log(mse / weights) + y * weights / mse)
        base = np.mean(np.log(mse) + y / mse)
        order = np.argsort(weights)
        qs = np.array_split(order, 4)
        return dict(corners=len(weights), measured=int(np.isfinite(x[mask]).all(axis=1).sum()),
                    nll=float(nll), constant_nll=float(base), weight_min=float(weights.min()),
                    weight_max=float(weights.max()), weight_p05_p50_p95=np.quantile(weights,[.05,.5,.95]).tolist(),
                    weight_vs_error_spearman=float(spearmanr(weights,y).statistic),
                    rms_by_increasing_weight_quartile_px=[float(np.sqrt(y[q].mean())) for q in qs])
    model["training"] = summarize(np.isin(seeds, list(TRAINING)))
    model["validation"] = summarize(np.isin(seeds, list(VALIDATION)))
    model["validation_by_seed"] = {str(s): summarize(seeds == s) for s in sorted(VALIDATION)}
    MODEL.write_text(json.dumps(model, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps(model["validation"]))


if __name__ == "__main__":
    fit()
