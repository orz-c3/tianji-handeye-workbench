"""Check the accuracy metrics shown when rebuilding simulated and physical runs."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .paired_report import AXIS_LABELS, METRICS, curve_name, generate_report


class AccuracyReportTest(unittest.TestCase):
    def write_trial(self, trial, has_truth):
        method = "depth_plane" if has_truth else "crv_board_pose"
        run = trial / "runs" / "seed_7" / ("run_" + method)
        run.mkdir(parents=True)
        fields = ("attempt", "view_id", "success", "fit_updated", "heldout_rmse_px",
                  "estimated_translation_mm", "estimated_rotation_deg", "heldout_plane_rmse_mm",
                  "rgb_board_translation_rms_mm", "rgb_board_rotation_rms_deg")
        if has_truth:
            fields += ("translation_mm", "rotation_deg")
        with (run / "curve.csv").open("w", newline="", encoding="utf-8") as stream:
            out = csv.DictWriter(stream, fieldnames=fields)
            out.writeheader()
            for i, pixels, offset, angle in ((1, .3, .2, .06), (2, .2, .3, .01), (3, .2, .1, .07)):
                row = dict(attempt=i, view_id=i, success=True, fit_updated=True, heldout_rmse_px=pixels,
                           estimated_translation_mm=.001, estimated_rotation_deg=.001, heldout_plane_rmse_mm=.01,
                           rgb_board_translation_rms_mm=.1, rgb_board_rotation_rms_deg=.1)
                if has_truth:
                    row.update(translation_mm=offset, rotation_deg=angle)
                out.writerow(row)
        summary = dict(method=method, seed=7, budget=3, successes=3, heldout_ids=[17, 18], heldout_successes=2,
                       heldout_failures=[], rgb_consistency={"status": "ok"}, depth_validation={"status": "ok"},
                       depth_plane={"heldout_plane_rmse_mm": .01})
        (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (run / "calibration.json").write_text("{}", encoding="utf-8")
        config = dict(methods=[method], seeds=[7], budget=3, validation_budget=2)
        (trial / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
        return method, run

    def test_regenerated_report_shows_only_available_requested_metrics(self):
        for has_truth in (True, False):
            with self.subTest(has_truth=has_truth), TemporaryDirectory() as directory:
                trial = Path(directory)
                method, run = self.write_trial(trial, has_truth)
                curve = (run / "curve.csv").read_bytes()
                page = generate_report(trial).read_text(encoding="utf-8")
                self.assertIn("全预算标定外参", page)
                self.assertIn("第 2 拍（0.200000）", page)
                self.assertIn(AXIS_LABELS[2], page)
                for label in AXIS_LABELS[:2]:
                    self.assertEqual(label in page, has_truth)
                result = json.loads((trial / "comparison.json").read_text(encoding="utf-8"))
                self.assertEqual(result["accuracy_metrics"], list(METRICS))
                entry = result["pairs"][0][method]
                expected = {"heldout_rmse_px": {"attempt": 2, "value": .2}}
                if has_truth:
                    expected.update(translation_mm={"attempt": 3, "value": .1}, rotation_deg={"attempt": 2, "value": .01})
                self.assertEqual(entry["minima"], expected)
                self.assertEqual(set(result["checkpoints"]["2"][method]), set(METRICS))
                self.assertTrue((trial / curve_name(3)).is_file())
                for forbidden in ("深度估计", "留出点到平面", "跨视角", "Spearman"):
                    self.assertNotIn(forbidden, page)
                for field in ("estimated_translation_mm", "rgb_consistency", "depth_validation", "heldout_plane_rmse_mm",
                              "rgb_board_rotation_rms_deg", "selected_gain_spearman"):
                    self.assertNotIn(field, json.dumps(result))
                self.assertEqual((run / "curve.csv").read_bytes(), curve)

    def test_failed_regeneration_leaves_old_summary_retryable(self):
        with TemporaryDirectory() as directory:
            trial = Path(directory)
            self.write_trial(trial, False)
            comparison = trial / "comparison.json"
            comparison.write_text("{}", encoding="utf-8")
            with patch("handeye.paired_report.plot", side_effect=OSError("plot unavailable")):
                with self.assertRaises(OSError):
                    generate_report(trial)
            self.assertEqual(json.loads(comparison.read_text(encoding="utf-8")), {})


if __name__ == "__main__":
    unittest.main()
