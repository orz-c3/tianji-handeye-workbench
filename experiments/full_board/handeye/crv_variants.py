"""Quality-weighted RGB-D information and continuous next-view search."""
import numpy as np

from .crv_board_visibility import BOARD_CONTINUOUS_ID_BASE, BOARD_MARGIN_PX, board_pixel_bounds, predicted_board_margin
from .cvg25_nbv import DEPTH_SIGMA_M, _OBSERVATION_SIGMAS, _linearize, _reference_in_tcp
from .cvg25_views import TCP_ORIENTATION, _solve_grid_pose
from .policies import Candidate
from .vision import IMAGE_SIZE, SQUARE_M


VARIANT_METHODS = ("crv2023_quality", "crv2023_anneal", "crv2023_quality_anneal")
ANNEAL_METHODS = ("crv2023_anneal", "crv2023_quality_anneal")
QUALITY_METHODS = ("crv2023_quality", "crv2023_quality_anneal")
CONTINUOUS_ID_BASE = {"crv2023_anneal": 50000, "crv2023_quality_anneal": 60000}
ANNEAL_STEPS = 32
COOLING = 0.90
DUPLICATE_TOL_M = 1e-4  # Same separation used when building the frozen CRV pool.


class _InformationScore:
    """One fixed pre-shot linearization shared by all candidate evaluations."""
    def __init__(self, observations, X, scale, reference, K, board_pose, quality, quality_model_path, full_board=False):
        self.X = X
        self.scale = scale
        self.reference = reference
        self.K = K
        self.board_rotation = None if board_pose is None else board_pose[:3, :3]
        self.quality = quality
        self.full_board = full_board
        self.quality_model_path = quality_model_path
        self.factor = None
        self.fallback_reason = None
        if quality and self.board_rotation is None:
            self.fallback_reason = "board orientation unavailable from acquired frames"
            return
        history = []
        for obs in observations:
            prediction, J = self.linearize(obs.view)
            if J is None:
                self.fallback_reason = "nonpositive predicted history depth"
                return
            if quality:
                # Successful historical measurements already exist, so their
                # noise covariance enters the information at full weight.
                rotation = (obs.T_camera_board[:3, :3] if obs.T_camera_board is not None
                            else self.board_rotation_in_camera(obs.view))
                _, covariance, _ = self.quality_at(obs.reference_pixel, obs.reference_depth_m * scale, rotation)
                history.append(self.whiten(J, covariance))
            else:
                history.append(J / _OBSERVATION_SIGMAS[:, None])
        _, factor = np.linalg.qr(np.vstack(history), mode="reduced")
        if np.linalg.matrix_rank(factor) == 7:
            self.factor = factor
        else:
            self.fallback_reason = "rank-deficient historical information"

    def linearize(self, view):
        point = _reference_in_tcp(view, self.reference)
        return _linearize(point, self.X, self.scale, self.K)

    def board_rotation_in_camera(self, view):
        return self.X[:3, :3].T @ view.T_base_gripper[:3, :3].T @ self.board_rotation

    def quality_at(self, pixel, depth, rotation):
        from .crv_quality import predict_quality
        return predict_quality(pixel, depth, rotation, self.K, model_path=self.quality_model_path)

    @staticmethod
    def whiten(J, covariance):
        pixel_jacobian = np.linalg.solve(np.linalg.cholesky(covariance), J[:2])
        return np.vstack((pixel_jacobian, J[2] / DEPTH_SIGMA_M))

    def evaluate(self, view):
        row = dict(view_id=int(view.id), predicted_gain=None)
        if self.full_board:
            margin = predicted_board_margin(view, self.X, self.reference, self.board_rotation, self.K)
            row["board_margin_px"] = margin
            if margin is None or margin < BOARD_MARGIN_PX:
                return row
        if self.factor is None:
            return row
        prediction, J = self.linearize(view)
        if J is None:
            return row
        pixel = prediction[:2]
        raw_depth = float(prediction[2])
        row.update(predicted_pixel=pixel.tolist(), predicted_depth_m=raw_depth)
        if np.any(pixel < 0) or np.any(pixel > np.asarray(IMAGE_SIZE) - 1):
            return row
        p = 1.0
        if self.quality:
            p, covariance, features = self.quality_at(
                pixel, raw_depth * self.scale, self.board_rotation_in_camera(view))
            row.update(p_valid=float(p), pixel_covariance_px2=covariance.tolist(), quality_features=features)
            whitened = self.whiten(J, covariance)
        else:
            whitened = J / _OBSERVATION_SIGMAS[:, None]
        normalized = np.linalg.solve(self.factor.T, whitened.T)
        update = np.eye(3) + normalized.T @ normalized
        gain = float(np.log(np.diag(np.linalg.cholesky(update))).sum())
        row.update(conditional_gain=gain, predicted_gain=float(p * gain))
        return row


def _bounds(depth, K, rotation=None):
    # Same visibility envelope and depth layers used for the frozen grid.
    low = np.ceil(2 * SQUARE_M * np.diag(K)[:2] / depth + 8)
    high = np.array(IMAGE_SIZE, dtype=float) - 1.0 - low
    if rotation is not None:
        board_low, board_high = board_pixel_bounds(depth, rotation, K)
        low, high = np.maximum(low, board_low), np.minimum(high, board_high)
    return low, high


def _continuous_search(method, robot, best_view, best_row, score, views, attempted_views, seed, attempt, plan):
    lo_z, hi_z = min(plan["depth_layers_m"]), max(plan["depth_layers_m"])
    best_depth = best_row["predicted_depth_m"] * score.scale
    rotation = (score.X[:3, :3].T @ TCP_ORIENTATION.T @ score.board_rotation
                if score.full_board else None)
    lo_uv, hi_uv = _bounds(best_depth, score.K, rotation)
    state = np.r_[(best_row["predicted_pixel"] - lo_uv) / (hi_uv - lo_uv),
                  (best_depth - lo_z) / (hi_z - lo_z) if hi_z > lo_z else 0.0]
    # Reprojection of the original discrete command may drift slightly beyond
    # the envelope after refitting. Reflection below confines all new proposals.
    current_gain = best_row["predicted_gain"]
    base_temperature = max(0.10 * current_gain, 1e-12)
    rng = np.random.default_rng([seed, attempt, 5107])
    occupied = np.array([v.T_base_gripper[:3, 3] for v in (*views, *attempted_views)])
    ids = BOARD_CONTINUOUS_ID_BASE if score.full_board else CONTINUOUS_ID_BASE
    continuous_id = ids[method] + attempt
    audit = dict(start_view_id=int(best_view.id), start_score=current_gain, seed_components=[seed, attempt, 5107],
                 steps=ANNEAL_STEPS, cooling=COOLING, initial_temperature=base_temperature,
                 feasible=0, duplicate=0, unreachable=0, accepted=0, accepted_downhill=0)
    for i in range(ANNEAL_STEPS):
        cooling = COOLING ** i
        # Reflect normalized coordinates at the boundary to retain proposal
        # variation near the image and depth limits.
        perturbed = state + rng.normal(0, 0.025 + 0.18 * np.sqrt(cooling), size=3)
        proposed = 1 - np.abs(np.mod(perturbed, 2) - 1)
        z = lo_z + proposed[2] * (hi_z - lo_z)
        lo_uv, hi_uv = _bounds(z, score.K, rotation)
        if np.any(lo_uv > hi_uv):
            continue
        uv = lo_uv + proposed[:2] * (hi_uv - lo_uv)
        point = np.linalg.solve(score.K, [*uv, 1.0]) * z
        target = score.reference - TCP_ORIENTATION @ (score.X[:3, :3] @ point + score.X[:3, 3])
        if np.min(np.linalg.norm(occupied - target, axis=1)) < DUPLICATE_TOL_M:
            audit["duplicate"] += 1
            continue
        try:
            q, pose = _solve_grid_pose(robot, target)
        except ValueError:
            audit["unreachable"] += 1
            continue
        view = Candidate(continuous_id, q, pose)
        result = score.evaluate(view)
        gain = result["predicted_gain"]
        if gain is None:
            continue
        audit["feasible"] += 1
        delta = gain - current_gain
        if delta >= 0 or rng.random() < np.exp(delta / (base_temperature * cooling)):
            state = proposed
            current_gain = gain
            audit["accepted"] += 1
            audit["accepted_downhill"] += int(delta < 0)
        if gain > best_row["predicted_gain"] + 1e-12:
            result.update(target_pixel=uv.tolist(), target_depth_m=float(z))
            best_view, best_row = view, result
    audit.update(winner="continuous" if best_view.id == continuous_id else "frozen_grid",
                 final_score=best_row["predicted_gain"])
    return best_view, best_row, audit


def select_variant_view(method, robot, candidates, observations, X, scale, base_reference, K, *,
                        seed, attempt, plan, attempted_views, board_pose=None, quality_model_path=None,
                        full_board=False):
    """Select against a common remaining grid, optionally refining in continuous (u,v,z)."""
    if method not in VARIANT_METHODS and not (method == "crv2023" and full_board):
        raise ValueError(f"Unsupported CRV variant: {method}")
    if full_board and board_pose is None:
        raise ValueError("Whole-board selection requires an estimated board orientation")
    views = sorted(candidates, key=lambda v: v.id)
    if not views:
        raise ValueError("No remaining CRV grid candidates")
    if X is None or scale is None or len(observations) < 3:
        raise ValueError("CRV variant selection requires geometric initialization")
    quality = method in QUALITY_METHODS
    score = _InformationScore(observations, X, scale, np.asarray(base_reference), K, board_pose, quality,
                              quality_model_path, full_board)
    rows = [score.evaluate(v) for v in views]
    decision = dict(selection_phase="fallback", predicted_gain=None, candidate_scores=rows)
    valid = [(v, r) for v, r in zip(views, rows) if r["predicted_gain"] is not None]
    if not valid:
        decision["fallback_reason"] = score.fallback_reason or "no visible candidate"
        if full_board:
            for view, row in zip(views, rows):
                if row["board_margin_px"] is not None and row["board_margin_px"] >= BOARD_MARGIN_PX:
                    decision["board_margin_px"] = row["board_margin_px"]
                    return view, decision
            raise ValueError("No unattempted candidate satisfies the predicted whole-board margin")
        return views[0], decision
    maximum = max(r["predicted_gain"] for _, r in valid)
    best_view, best_row = next((v, r) for v, r in valid if maximum - r["predicted_gain"] <= 1e-12)
    if method in ANNEAL_METHODS:
        best_view, best_row, audit = _continuous_search(
            method, robot, best_view, best_row, score, views, attempted_views, seed, attempt, plan)
        decision["annealing"] = audit
        if audit["winner"] == "continuous":
            rows.append(best_row)
    decision.update(selection_phase="information_gain", **{k: v for k, v in best_row.items() if k != "view_id"})
    return best_view, decision
