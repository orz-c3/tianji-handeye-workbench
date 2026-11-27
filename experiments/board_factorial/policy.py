"""Multi-orientation, multi-corner CRV variants for the paired board-visibility experiment."""
import numpy as np

from handeye.crv_board_pose import _bootstrap, _information, _projection
from handeye.crv_variants import ANNEAL_METHODS, ANNEAL_STEPS, COOLING, QUALITY_METHODS
from handeye.cvg25_nbv import PIXEL_SIGMA_PX
from handeye.policies import Candidate
from handeye.vision import BOARD_SIZE_M, IMAGE_SIZE, _board

from .pool import BOOTSTRAP_MARGIN_PX, allowed_joints, nominal_margin, plausible_view


def _skew(v):
    """Matrices implementing v cross p, with arbitrary leading batch dimensions."""
    return np.cross(v[..., None, :], np.eye(3)).swapaxes(-1, -2)


def _marginal_logdet(matrices):
    return np.linalg.slogdet(matrices)[1] - np.linalg.slogdet(matrices[..., 6:, 6:])[1]


class _Scorer:
    def __init__(self, observations, X, Y, K, full_board, quality):
        self.X, self.Y, self.K = X, Y, K
        self.full_board, self.quality = full_board, quality
        self.points = _board().getChessboardCorners().astype(float)
        w, h = BOARD_SIZE_M
        self.outline = np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]])
        self.history = np.eye(12) * 1e-6
        for obs in observations:
            pose = np.linalg.solve(obs.view.T_base_gripper @ X, Y)
            xyz, uv = _projection(pose, obs.object_points, K)
            pos = xyz[:, 2] > 1e-8
            self.history += _information(pose, obs.object_points[pos], xyz[pos], uv[pos], K)
        self.before = _marginal_logdet(self.history)

    def evaluate(self, views):
        """Batch the same 12-parameter projection Jacobians as crv_board_pose.choose."""
        grips = np.stack([v.T_base_gripper for v in views])
        poses = np.linalg.solve(grips @ self.X, np.broadcast_to(self.Y, grips.shape))
        rotation = poses[:, :3, :3]
        xyz = self.points @ rotation.swapaxes(1, 2) + poses[:, None, :3, 3]
        uvw = xyz @ self.K.T
        uv = uvw[:, :, :2] / np.maximum(uvw[:, :, 2:], 1e-8)
        outer = self.outline @ rotation.swapaxes(1, 2) + poses[:, None, :3, 3]
        h = outer @ self.K.T
        outer_uv = h[:, :, :2] / np.maximum(h[:, :, 2:], 1e-8)
        last = np.asarray(IMAGE_SIZE) - 1
        margin = np.minimum(outer_uv, last - outer_uv).min(axis=(1, 2))
        in_frame = ((xyz[:, :, 2] > 1e-8) & (uv >= 4).all(axis=2) & (uv <= last - 4).all(axis=2))
        counts = in_frame.sum(axis=1)
        # Projected planar chess points must contain two independent board-coordinate directions.
        xy = self.points[:, :2]
        centres = (in_frame @ xy) / np.maximum(counts, 1)[:, None]
        centred = (xy[None, :, :] - centres[:, None, :]) * in_frame[:, :, None]
        independent = np.linalg.det(centred.swapaxes(1, 2) @ centred) > 1e-14
        eligible = ((counts >= 6) & independent & (outer[:, :, 2] > 0).all(axis=1) &
                    (np.einsum("ni,ni->n", rotation[:, :, 2], poses[:, :3, 3]) > 0))
        if self.full_board:
            eligible &= margin >= 8.0
        indices = np.flatnonzero(eligible)
        rows = [dict(view_id=int(v.id), predicted_gain=None, predicted_visible_corners=int(counts[i]),
                     board_margin_px=float(margin[i]) if (outer[i, :, 2] > 0).all() else None)
                for i, v in enumerate(views)]
        if not len(indices):
            return rows

        rot, cam, image = rotation[indices], xyz[indices], uv[indices]
        d_xyz = np.empty((*cam.shape[:2], 3, 12))
        d_xyz[..., :3] = -np.eye(3)
        d_xyz[..., 3:6] = _skew(cam)
        d_xyz[..., 6:9] = rot[:, None, :, :]
        d_xyz[..., 9:] = -rot[:, None, :, :] @ _skew(self.points)
        d_pixel = (self.K[:2] - image[..., None] * self.K[2]) / np.maximum(cam[:, :, 2, None, None], 1e-8)
        jac = ((d_pixel @ d_xyz) * in_frame[indices, :, None, None] / PIXEL_SIGMA_PX).reshape(len(indices), -1, 12)
        added = jac.swapaxes(1, 2) @ jac
        if self.quality is None:
            p_valid = retained = np.ones(len(indices))
        else:
            p_valid, retained = self.quality(poses[indices], self.K)
        gain = 0.5 * (_marginal_logdet(self.history + retained[:, None, None] * added) - self.before)
        for i, probability, fraction, delta in zip(indices, p_valid, retained, gain):
            row = rows[i]
            row["predicted_gain"] = float(probability * delta)
            if self.quality is not None:
                row.update(p_valid=float(probability), expected_corner_fraction=float(fraction), conditional_gain=float(delta))
        return rows


def _anneal(method, views, rows, best, scorer, robot, attempted, seed, attempt):
    index, row = best
    winner, start = views[index], row
    current_q = winner.q
    current_gain = start["predicted_gain"]
    temp = max(current_gain * 0.1, 1e-12)
    rng = np.random.default_rng([seed, attempt, 5107])
    occupied = np.stack([v.q for v in (*views, *attempted)])
    continuous_id = (100000 if method == "crv2023_anneal" else 200000) + int(scorer.full_board)*10000 + attempt
    audit = dict(steps=ANNEAL_STEPS, cooling=COOLING, start_view_id=int(winner.id), start_score=current_gain,
                 initial_temperature=temp, seed_components=[seed, attempt, 5107], feasible=0, duplicate=0,
                 outside_workspace=0, ineligible_projection=0, accepted=0, accepted_downhill=0)
    for step in range(ANNEAL_STEPS):
        cooling = COOLING ** step
        proposal = current_q + rng.normal(0, 0.012 + 0.055 * np.sqrt(cooling), size=7)
        if np.min(np.max(np.abs(occupied - proposal), axis=1)) < 1e-4:
            audit["duplicate"] += 1
            continue
        if not allowed_joints(robot, proposal):
            audit["outside_workspace"] += 1
            continue
        trial = Candidate(continuous_id, proposal, robot.flange(proposal))
        if not plausible_view(trial):
            audit["outside_workspace"] += 1
            continue
        trial_row = scorer.evaluate([trial])[0]
        if trial_row["predicted_gain"] is None:
            audit["ineligible_projection"] += 1
            continue
        audit["feasible"] += 1
        gain = trial_row["predicted_gain"]
        delta = gain - current_gain
        if delta >= 0 or rng.random() < np.exp(delta / (temp * cooling)):
            current_q, current_gain = proposal, gain
            audit["accepted"] += 1
            audit["accepted_downhill"] += int(delta < 0)
        if gain > row["predicted_gain"] + 1e-12:
            winner, row = trial, trial_row
    continuous = winner.id == continuous_id
    if continuous:
        rows.append(row)
    audit.update(winner="continuous" if continuous else "frozen_grid", final_score=row["predicted_gain"])
    return winner, row, audit


def choose_variant(method, views, observations, X, Y, K, robot, *, seed, attempt, full_board, attempted, quality=None):
    """Select an unattempted command using only preceding observations and configured fixture priors."""
    views = sorted(views, key=lambda v: v.id)
    if method not in ("crv2023", *QUALITY_METHODS, *ANNEAL_METHODS):
        raise ValueError(f"Unknown CRV variant {method}")
    if not views:
        raise ValueError("No unattempted views")
    if X is None or Y is None or len(observations) < 3:
        safe = [v for v in views if not full_board or nominal_margin(v) >= BOOTSTRAP_MARGIN_PX]
        if not safe:
            raise ValueError("Bootstrap has no unattempted candidate within nominal board clearance")
        selected, decision = _bootstrap(safe, observations)
        winner = next(v for v in safe if v.id == selected)
        decision.update(nominal_board_margin_px=float(nominal_margin(winner)))
        return winner, decision

    predictor = None
    if method in QUALITY_METHODS:
        if quality is None:
            from .quality import predict
            quality = predict
        predictor = quality
    scorer = _Scorer(observations, X, Y, K, full_board, predictor)
    rows = scorer.evaluate(views)
    valid = [(i, row) for i, row in enumerate(rows) if row["predicted_gain"] is not None]
    if not valid:
        raise ValueError(f"No unattempted multi-corner candidate satisfies full_board={full_board} and PnP geometry")
    best = max(valid, key=lambda item: item[1]["predicted_gain"])
    i, row = best
    winner = views[i]
    decision = dict(selection_phase="information_gain", candidate_scores=rows)
    if method in ANNEAL_METHODS:
        winner, row, audit = _anneal(method, views, rows, best, scorer, robot, attempted, seed, attempt)
        decision["annealing"] = audit
    decision.update({k: v for k, v in row.items() if k != "view_id"})
    return winner, decision
