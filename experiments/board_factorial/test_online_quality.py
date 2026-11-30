"""Regression tests for causal per-head gate scoring without an image bank."""

from types import SimpleNamespace
import unittest

import numpy as np

from handeye.vision import K
from .online_quality import OnlineQuality, candidate_rules, first_trigger


class OnlineGateTests(unittest.TestCase):
    def test_shared_trajectory_shadow_and_live_gates(self):
        gates = {head: candidate_rules(head)[0] for head in ("p", "r")}
        online = OnlineQuality(gates)
        shadow = OnlineQuality({"p": None, "r": None}, baseline=True)
        trace = []
        for step in range(54):
            tcp = np.eye(4)
            tcp[:3, 3] = (.1, .075, -(2., .3, .8, .4)[step % 4])
            view = SimpleNamespace(id=step, T_base_gripper=tcp)
            estimate = None if step < 4 else np.eye(4)
            valid = step % 4 != 0
            corners = 0 if not valid else (9 if step % 4 == 2 else 35)
            for model in (online, shadow):
                before = model.before(view, estimate, estimate, K)
                p, r = model.predict(np.linalg.inv(tcp), K)
                if not model.active["p"]:
                    self.assertEqual(p, 1.)
                if not model.active["r"]:
                    self.assertEqual(r, 1.)
                entry = model.after(before, valid, corners, measured_tcp=tcp)
                if step == 4:
                    self.assertEqual(entry["p"]["n_train"], 4)
                    self.assertEqual(entry["r"]["n_train"], 3)
                self.assertEqual(entry["p"]["n_scored"], max(step - 3, 0))
                if not valid:
                    self.assertIsNone(entry["r"]["delta"])
                if entry["p"]["delta"] is not None:
                    scored = entry["p"]
                    self.assertAlmostEqual(scored["delta"], (valid - scored["reference"]) ** 2
                                           - (valid - before["p"]["prediction"]) ** 2)
                if model is shadow:
                    trace.append(entry)

        self.assertEqual(shadow.active, {"p": False, "r": False})
        self.assertEqual(online.triggered_at, {"p": 12, "r": 15})
        for head in ("p", "r"):
            self.assertEqual(first_trigger(trace, head, gates[head]), online.triggered_at[head])

    def test_each_candidate_requires_two_gates(self):
        for name in ("p", "r"):
            rule = {"p": None, "r": None}
            rule[name] = candidate_rules(name)[0]
            with self.assertRaises(ValueError):
                OnlineQuality(rule)

    def test_scored_sample_interval_and_legacy_snapshot(self):
        gate = dict(min_samples=4, margin=.005)
        legacy = OnlineQuality({"p": gate, "r": gate})
        self.assertEqual(legacy.rule, {"p": gate, "r": gate})
        mixed = OnlineQuality({"p": dict(gate, check_interval=1), "r": gate})
        trace = []
        for sample in range(1, 9):
            score = dict(n_scored=sample, delta=.2, mean_delta=.2, last4_delta=.2,
                         both_size_bins=sample >= 5, class_balance_ok=True)
            trace.append(dict(attempt=sample + 7, p=score, r=score))
        self.assertEqual(first_trigger(trace, "p", mixed.rule["p"]), 12)
        self.assertEqual(first_trigger(trace, "r", mixed.rule["r"]), 15)
        self.assertEqual(first_trigger(trace, "p", legacy.rule["p"]), 15)

    def test_invalid_check_interval(self):
        gate = dict(min_samples=4, margin=.005)
        for invalid in (0, -1, 1.5, True):
            with self.subTest(interval=invalid), self.assertRaises(ValueError):
                OnlineQuality({"p": dict(gate, check_interval=invalid), "r": gate})

    def test_repeated_view_success_never_opens_gate(self):
        model = OnlineQuality({head: candidate_rules(head)[0] for head in ("p", "r")})
        tcp = np.eye(4)
        tcp[:3, 3] = (.1, .075, -.5)
        for step in range(24):
            view = SimpleNamespace(id=step, T_base_gripper=tcp)
            before = model.before(view, np.eye(4), np.eye(4), K)
            row = model.after(before, True, 30)
        self.assertEqual(row["p"]["n_scored"], 23)
        self.assertFalse(row["p"]["class_balance_ok"])
        self.assertFalse(row["r"]["both_size_bins"])
        self.assertEqual(model.triggered_at, {"p": None, "r": None})


if __name__ == "__main__":
    unittest.main()
