"""Online PnP success and corner-retention models with optional capture history.

Only call before() for the command selected for acquisition. Candidate scoring is
read-only. after() scores the pre-capture predictions, tests the two gates, then
trains on the new labels. Neither geometry nor prediction uses simulation truth.
"""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from .quality import FEATURES, _features


HEADS = ("p", "r")
MARGINS = {"p": (0., .005, .01), "r": (0., .001, .003)}
# A 4x4 ArUco payload with its one-cell border has six cells on each side.
# Three pixels per cell defines the two size bins independent of any image bank.
SHORT_AXIS_SPLIT_PX = 18.
# Physical floors bound the gain from near-constant features in early fits.
SCALE_FLOOR = (.10, .25, .10, .15)


def candidate_rules(name):
    return [dict(min_samples=n, margin=m) for n in (8, 12, 16) for m in MARGINS[name]]


def _validate_rule(rule, *, baseline=False):
    if not isinstance(rule, dict) or set(rule) != set(HEADS):
        raise ValueError("Expected online gate rules for p and r")
    clean = {}
    for name, gate in rule.items():
        if baseline and gate is None and all(value is None for value in rule.values()):
            clean[name] = None
            continue
        if not isinstance(gate, dict) or set(gate) - {"check_interval"} != {"min_samples", "margin"}:
            raise ValueError(f"Invalid online gate for {name}")
        n, margin = gate["min_samples"], gate["margin"]
        if type(n) is not int or n < 4 or not np.isfinite(margin) or margin < 0:
            raise ValueError(f"Invalid sample count or advantage threshold for {name}")
        clean[name] = dict(min_samples=n, margin=float(margin))
        if "check_interval" in gate:
            interval = gate["check_interval"]
            if type(interval) is not int or interval < 1:
                raise ValueError(f"Invalid check interval for {name}")
            clean[name]["check_interval"] = interval
    return clean


def load_rule(path):
    return _validate_rule(json.loads(Path(path).read_text(encoding="utf-8-sig")))


def _checkpoint(row, rule):
    if rule is None or row["delta"] is None:
        return False
    offset = row["n_scored"] - rule["min_samples"]
    # Archived rules omitted the interval and checked every fourth scored sample.
    return offset >= 0 and offset % rule.get("check_interval", 4) == 0


def _ready(row, rule):
    return (_checkpoint(row, rule) and row["class_balance_ok"]
            and row["both_size_bins"] and row["mean_delta"] > rule["margin"]
            and row["last4_delta"] > 0.)


def first_trigger(rows, name, rule):
    """First post-shot checkpoint, in acquisition attempts, on this trajectory."""
    return next((row["attempt"] for row in rows if _ready(row[name], rule)), None)


class _Head:
    def __init__(self):
        self.features = []
        self.targets = []
        self.deltas = []
        self.delta_sum = 0.
        self.size_bins = set()
        self.scored_ones = 0
        self.mean = np.zeros(len(FEATURES))
        self.scale = np.ones(len(FEATURES))
        self.coef = np.zeros(1 + len(FEATURES))
        self.reference = None

    def _design(self, features):
        z = np.clip((features - self.mean) / self.scale, -4., 4.)
        return np.column_stack((np.ones(len(features)), z))

    def predict(self, features):
        return expit(self._design(features) @ self.coef)

    def train(self, features, target):
        self.features.append(features)
        self.targets.append(target)
        self.fit()

    def fit(self):
        x, y = np.array(self.features), np.array(self.targets)
        self.reference = float(y.mean())
        self.mean = x.mean(axis=0)
        self.scale = np.maximum(x.std(axis=0), SCALE_FLOOR)
        design = self._design(x)
        # Ridge logistic fit for binary or fractional labels. Two symmetric
        # pseudo-observations at the feature centre regularize the intercept
        # even when every real observation so far had the same outcome.
        penalty = np.diag([0., *([2.] * len(FEATURES))])
        b = np.zeros(design.shape[1])
        b[0] = np.log((y.sum() + 1) / (len(y) - y.sum() + 1))
        for _ in range(20):
            prob = expit(design @ b)
            centre = expit(b[0])
            gradient = design.T @ (prob - y) + penalty @ b
            gradient[0] += 2 * centre - 1
            hessian = (design.T * (prob * (1 - prob))) @ design + penalty
            hessian[0, 0] += 2 * centre * (1 - centre)
            step = np.linalg.solve(hessian, gradient)
            magnitude = np.max(np.abs(step))
            b -= step / max(1., magnitude / 2.)
            if magnitude < 1e-8:
                break
        self.coef = b

    def score(self, name, before, target, size_bin):
        prediction, reference = before["prediction"], before["reference"]
        delta = None
        if target is not None and prediction is not None and reference is not None:
            delta = (target - reference) ** 2 - (target - prediction) ** 2
            self.deltas.append(delta)
            self.delta_sum += delta
            self.size_bins.add(size_bin)
            self.scored_ones += int(target == 1)
        n = len(self.deltas)
        return dict(**before, target=target, delta=delta, n_scored=n,
                    mean_delta=self.delta_sum / n if n else None,
                    last4_delta=float(np.mean(self.deltas[-4:])) if n >= 4 else None,
                    both_size_bins=len(self.size_bins) == 2,
                    class_balance_ok=name == "r" or 2 <= self.scored_ones <= n - 2)


class OnlineQuality:
    """Each episode starts with a private model fitted to its history snapshot."""

    def __init__(self, rule, *, baseline=False, history=()):
        self.rule = _validate_rule(rule, baseline=baseline)
        self.triggered_at = dict.fromkeys(HEADS)
        self._heads = {name: _Head() for name in HEADS}
        self._bootstrap = []
        self._attempt = 0
        self._pending = None
        self.training_samples = []
        self._load_history(history)

    def _load_history(self, history):
        # Consume the recorded predictions in acquisition order. Fitting on all
        # the historical labels and re-scoring that fit would leak each outcome.
        for sample in history:
            if sample["features"] is None:
                continue
            features = np.asarray(sample["features"], dtype=float)
            if features.shape != (len(FEATURES),) or not np.isfinite(features).all():
                raise ValueError("Invalid historical quality features")
            success, corners, visible = sample["success"], sample["corners"], sample["visible_corners"]
            if type(success) is not bool or type(corners) is not int or corners < 0:
                raise ValueError("Invalid historical quality labels")
            if type(visible) is not int or visible < 0:
                raise ValueError("Invalid historical visible corner count")
            targets = dict(p=float(success), r=self._fraction(success, corners, visible))
            size_bin = int(features[1] >= np.log(SHORT_AXIS_SPLIT_PX))
            for name, head in self._heads.items():
                target = targets[name]
                if target is None:
                    continue
                head.features.append(features)
                head.targets.append(target)
                prior = sample.get("before", {}).get(name)
                if prior is not None and sample["geometry_source"] == "before":
                    score = head.score(name, prior, target, size_bin)
                    if _checkpoint(score, self.rule[name]):
                        # At a new session boundary use the most recent scheduled
                        # check. An early success can be stale after later batches.
                        self.triggered_at[name] = 0 if _ready(score, self.rule[name]) else None
        for head in self._heads.values():
            if head.targets:
                head.fit()

    @property
    def active(self):
        return {name: t is not None for name, t in self.triggered_at.items()}

    def predict(self, camera_board, K):
        poses = np.asarray(camera_board)
        n = poses.reshape(-1, 4, 4).shape[0]
        enabled = self.active
        features = _features(poses, K)[0] if any(enabled.values()) else None
        values = tuple(self._heads[name].predict(features) if enabled[name] else np.ones(n)
                       for name in HEADS)
        return tuple(float(a[0]) for a in values) if poses.ndim == 2 else values

    def _train(self, features, success, fraction):
        self._heads["p"].train(features, float(success))
        if fraction is not None:
            self._heads["r"].train(features, fraction)

    @staticmethod
    def _fraction(success, corners, visible):
        if success and visible is not None and visible > 0:
            return min(1., corners / visible)
        return None

    def finish(self, X, Y, K):
        """Resolve early shots when geometry first exists, including after the final shot."""
        if X is None or Y is None:
            return
        # These features are retrospective. They can train the two heads, but
        # no prediction existed when these photos were acquired.
        for tcp, sample in self._bootstrap:
            features, visible = _features(np.linalg.solve(tcp @ X, Y), K)
            count = int(visible[0])
            sample.update(features=features[0].tolist(), visible_corners=count, geometry_source="bootstrap")
            fraction = self._fraction(sample["success"], sample["corners"], count)
            self._train(features[0], sample["success"], fraction)
        self._bootstrap.clear()

    def before(self, view, X, Y, K):
        if self._pending is not None:
            raise RuntimeError("Previous online prediction has no observed outcome")
        features, visible, size_bin = None, None, None
        tcp = np.asarray(view.T_base_gripper, dtype=float)
        if X is not None and Y is not None:
            self.finish(X, Y, K)
            pose = np.linalg.solve(tcp @ X, Y)
            geom, count = _features(pose, K)
            features = geom[0]
            visible = int(count[0])
            size_bin = int(features[1] >= np.log(SHORT_AXIS_SPLIT_PX))
        entry = dict(attempt=self._attempt + 1, view_id=int(view.id), active_before=self.active,
                     features=None if features is None else features.tolist(),
                     visible_corners=visible, size_bin=size_bin)
        for name, head in self._heads.items():
            prediction = float(head.predict(features[None])[0]) if features is not None and head.targets else None
            entry[name] = dict(prediction=prediction, reference=head.reference, n_train=len(head.targets))
        self._pending = (entry, tcp.copy())
        return entry

    def after(self, before, success, corners, *, measured_tcp=None):
        if self._pending is None or before is not self._pending[0]:
            raise ValueError("Outcome must match the pending pre-capture prediction")
        corners = int(corners)
        if corners < 0:
            raise ValueError("Negative detected corner count")
        success = bool(success)
        self._attempt += 1
        targets = dict(p=float(success), r=self._fraction(success, corners, before["visible_corners"]))
        row = dict(before, success=success, corners=corners)
        sample = dict(attempt=self._attempt, view_id=before["view_id"], success=success, corners=corners,
                      features=before["features"], visible_corners=before["visible_corners"],
                      geometry_source="before" if before["features"] is not None else None,
                      before={name: {k: before[name][k] for k in ("prediction", "reference")} for name in HEADS})
        self.training_samples.append(sample)
        for name, head in self._heads.items():
            row[name] = head.score(name, before[name], targets[name], before["size_bin"])
            if self.triggered_at[name] is None and _ready(row[name], self.rule[name]):
                self.triggered_at[name] = self._attempt
        if before["features"] is None:
            tcp = self._pending[1] if measured_tcp is None else np.asarray(measured_tcp, dtype=float)
            self._bootstrap.append((tcp.copy(), sample))
        else:
            self._train(np.asarray(before["features"]), success, targets["r"])
        self._pending = None
        row.update(active_after=self.active, triggered_at=dict(self.triggered_at))
        return row
