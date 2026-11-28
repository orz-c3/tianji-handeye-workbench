"""Per-marker decoding reliability for the experimental CRV selection policy."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from experiments.board_factorial.quality import ROOT, SOURCES, TRAINING, VALIDATION
from handeye.vision import IMAGE_SIZE, K, _board, cv2

MODEL = Path(__file__).with_name("marker_model.json")
FEATURES = ("log_short_span_px", "edge_margin_clipped_px", "incidence_cos", "image_radius")


@lru_cache(maxsize=1)
def geometry():
    board = _board()
    quads = np.asarray(board.getObjPoints(), dtype=float)
    centers = quads.mean(axis=1)
    corners = board.getChessboardCorners()
    # Python bindings do not expose CharucoBoard::getNearestMarkerIdx().
    distances = np.linalg.norm(corners[:, None, :] - centers, axis=-1)
    neighbors = np.argsort(distances, axis=1)[:, :2]
    nearest = np.isclose(distances, distances.min(axis=1)[:, None], atol=1e-7)
    if (not np.all(nearest.sum(axis=1) == 2) or
            cv2.aruco.CharucoParameters().minMarkers != 2):
        raise ValueError("Expected two adjacent required markers for each ChArUco corner")
    return quads, board.getIds().ravel().tolist(), neighbors


def _features(poses, intrinsics):
    """Project all four physical corners of each marker, keeping its board ID."""
    poses = np.asarray(poses, dtype=float).reshape(-1, 4, 4)
    quads = geometry()[0]
    xyz = quads.reshape(-1, 3) @ poses[:, :3, :3].transpose(0, 2, 1) + poses[:, None, :3, 3]
    xyz = xyz.reshape(len(poses), *quads.shape)
    h = xyz @ intrinsics.T
    uv = h[..., :2] / np.maximum(h[..., 2:], 1e-6)
    # Mean of opposite side vectors. Area / long side approximates the shortest
    # distance across the code, including foreshortening along a diagonal.
    a = ((uv[:, :, 1] - uv[:, :, 0]) + (uv[:, :, 2] - uv[:, :, 3])) * .5
    b = ((uv[:, :, 3] - uv[:, :, 0]) + (uv[:, :, 2] - uv[:, :, 1])) * .5
    area = np.abs(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0])
    span = area / np.maximum(np.maximum(np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)), 1e-8)
    border = np.minimum(uv, np.array(IMAGE_SIZE) - 1 - uv).min(axis=(-1, -2))
    center = xyz.mean(axis=2)
    incidence = (center * poses[:, None, :3, 2]).sum(axis=-1) / np.maximum(np.linalg.norm(center, axis=-1), 1e-6)
    radius = np.linalg.norm((uv.mean(axis=2) - intrinsics[:2, 2]) / (np.array(IMAGE_SIZE) / 2), axis=-1)
    valid = (xyz[..., 2].min(axis=-1) > 0) & (incidence > 0) & (border >= 0)
    features = np.stack((np.log(np.maximum(span, .1)), np.clip(border, 0, 16), incidence, radius), axis=-1)
    return features, valid, uv.mean(axis=2), span


@lru_cache(maxsize=1)
def _read_model():
    model = json.loads(MODEL.read_text(encoding="utf-8"))
    if model["marker_ids"] != geometry()[1] or model["features"] != list(FEATURES):
        raise ValueError("Frozen marker model does not match the board or feature order")
    return model


def _predict(features, visible, model):
    z = np.clip((features - model["mean"]) / model["scale"], -5., 5.)
    logits = (z @ model["coefficients"]) + model["intercept"] + np.asarray(model["id_offsets"])
    return np.where(visible, expit(logits), 0.)


def predict_markers(camera_board, K):
    """Return a batch of per-ID probabilities in CharucoBoard.getIds() order."""
    features, visible, _, _ = _features(camera_board, K)
    return _predict(features, visible, _read_model())


def predict_corner_support(camera_board, K):
    """Return (batch, 35) two-neighbor support estimates in chess corner ID order."""
    probabilities = predict_markers(camera_board, K)
    neighbors = geometry()[2]
    # Independence approximation, checked against paired decodes on held seeds.
    return probabilities[:, neighbors[:, 0]] * probabilities[:, neighbors[:, 1]]


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _historical_data():
    ref = ROOT / "results/tianji/paired/20261126_175700_490304"
    reference_file = ref / _read(ref / "run_config.json")["run_folders"]["7"]["cvg25_grid"] / "summary.json"
    calibration = _read(reference_file)
    X, Y = [np.array(calibration[k]) for k in ("T_gripper_camera", "T_base_board")]
    records, seen = [], set()
    for source in SOURCES:
        for manifest_file in sorted((ROOT / source).glob("seed_*/manifest.json")):
            manifest = _read(manifest_file)
            seed = manifest["seed"]
            if seed not in TRAINING | VALIDATION:
                continue
            for row in manifest["views"]:
                if "image" not in row or row["id"] in manifest["holdout_ids"]:
                    continue
                path = manifest_file.parent / row["image"]
                digest = sha256(path.read_bytes()).digest()
                if digest in seen:
                    continue
                seen.add(digest)
                tcp = row.get("T_measured", row["T_base_gripper"])
                records.append((seed, path, np.linalg.solve(tcp @ X, Y)))
    seeds = np.asarray([r[0] for r in records])
    features, visible, projections, spans = _features([r[2] for r in records], K)
    labels = np.zeros(visible.shape, dtype=bool)
    corner_labels = np.zeros((len(records), len(geometry()[2])), dtype=bool)
    detector = cv2.aruco.CharucoDetector(_board())
    by_id = {id_: i for i, id_ in enumerate(geometry()[1])}
    wrong_id = wrong_position = 0
    for i, (_, path, _) in enumerate(records):
        bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot decode {path}")
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        _, corner_ids, quads, ids = detector.detectBoard(gray)
        if corner_ids is not None:
            corner_labels[i, corner_ids.ravel()] = True
        if ids is None:
            continue
        for quad, marker_id in zip(quads, ids.ravel(), strict=True):
            j = by_id.get(int(marker_id))
            if j is None:
                wrong_id += 1
                continue
            offset = np.linalg.norm(quad.reshape(4, 2).mean(axis=0) - projections[i, j])
            if offset <= max(3., .35 * spans[i, j]):
                labels[i, j] = True
            else:
                wrong_position += 1
    return (seeds, features, visible, labels, corner_labels, reference_file.relative_to(ROOT).as_posix(),
            {"unknown_id": wrong_id, "id_at_wrong_position": wrong_position,
             "matched_but_nominally_cropped": int((labels & ~visible).sum())})


def fit():
    seeds, features, visible, labels, corner_labels, reference, mismatches = _historical_data()
    train = np.isin(seeds, list(TRAINING))
    sample = train[:, None] & visible
    mean, scale = features[sample].mean(axis=0), np.maximum(features[sample].std(axis=0), .01)
    z = np.clip((features[sample] - mean) / scale, -5., 5.)
    ids = np.where(sample)[1]
    y = labels[sample]
    n_features = len(FEATURES)
    n_ids = len(geometry()[1])

    def objective(w):
        intercept, beta, offsets = w[0], w[1:1+n_features], w[1+n_features:]
        logits = intercept + z @ beta + offsets[ids]
        error = expit(logits) - y
        loss = (np.logaddexp(0, logits) - y * logits).sum() + beta @ beta + 8 * (offsets @ offsets)
        grad = np.r_[error.sum(), z.T @ error + 2 * beta,
                     np.bincount(ids, weights=error, minlength=n_ids) + 16 * offsets]
        return loss, grad

    fitted = minimize(objective, np.zeros(1 + n_features + n_ids), jac=True, method="L-BFGS-B")
    if not fitted.success:
        raise RuntimeError(fitted.message)
    w = fitted.x
    model = dict(features=list(FEATURES), marker_ids=geometry()[1], mean=mean.tolist(), scale=scale.tolist(),
                 intercept=float(w[0]), coefficients=w[1:1+n_features].tolist(), id_offsets=w[1+n_features:].tolist(),
                 sources=SOURCES, historical_camera_board_fit=reference, training_seeds=sorted(TRAINING),
                 validation_seeds=sorted(VALIDATION), opencv_version=cv2.__version__, label_matching=mismatches)
    prediction = _predict(features, visible, model)
    held = ~train
    held_visible = held[:, None] & visible
    neighbors = geometry()[2]
    paired = labels[:, neighbors].all(axis=2)
    support = prediction[:, neighbors].prod(axis=2)
    baseline = np.where(visible, y.mean(), 0.)

    def mse(target, predicted):
        return float(np.mean((target - predicted) ** 2))

    for name, split in (("training", train), ("validation", held)):
        model[name] = dict(images=int(split.sum()), visible_markers=int(visible[split].sum()),
                           matched_visible_markers=int((visible[split] & labels[split]).sum()),
                           measured_success_by_id=labels[split].sum(axis=0).tolist())
    model["validation"].update(
        marker_brier_visible=mse(labels[held_visible], prediction[held_visible]),
        constant_marker_brier_visible=mse(labels[held_visible], y.mean()),
        pair_brier=mse(paired[held], support[held]),
        constant_visible_pair_brier=mse(paired[held], baseline[held][:, neighbors].prod(axis=2)),
        charuco_corner_brier=mse(corner_labels[held], support[held]),
        constant_visible_charuco_corner_brier=mse(corner_labels[held], baseline[held][:, neighbors].prod(axis=2)))
    MODEL.write_text(json.dumps(model, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: model[k] for k in ("training", "validation", "label_matching")}))


if __name__ == "__main__":
    fit()
