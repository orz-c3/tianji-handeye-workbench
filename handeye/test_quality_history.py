import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import quality_library
from .paired_experiment import ONLINE_METHOD, experiment
from .quality_history import FILENAME, read_history


class QualityHistoryIntegrationTest(unittest.TestCase):
    def test_paired_capture_freezes_history_before_the_first_seed(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            args = SimpleNamespace(backend="pinhole", captures=None, robot_version="696", methods=[ONLINE_METHOD],
                                   budget=8, validation_budget=2, seeds=[7], output=root / "results",
                                   condition_note="工位 A")
            with patch.object(quality_library, "DEFAULT_LIBRARY_ROOT", root / "libraries"):
                cold = experiment(args)
                cold_config = json.loads((cold / "run_config.json").read_bytes())
                library = Path(cold_config["quality_library"])
                self.assertEqual(cold_config["online_quality_history"]["frame_count"], 0)
                args.quality_library, args.condition_note, args.seeds = library, "", [19, 42]
                warm = experiment(args)
            config = json.loads((warm / "run_config.json").read_bytes())
            initial_history = read_history(warm, config["online_quality_history"])
            self.assertEqual(len(initial_history["samples"]), 8)
            for seed in args.seeds:
                run = warm / config["run_folders"][str(seed)][ONLINE_METHOD]
                summary = json.loads((run / "summary.json").read_bytes())
                self.assertEqual(read_history(run, summary["online_quality_history"]), initial_history)
                audit = json.loads((run / "online_quality.jsonl").read_bytes().splitlines()[0])
                self.assertEqual(audit["p"]["n_train"], 8)
            latest = quality_library.library_info(library)
            self.assertEqual((latest["batch_count"], latest["frame_count"]), (3, 24))

            (warm / FILENAME).write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "指纹"):
                read_history(warm, config["online_quality_history"])
            self.assertEqual(read_history(root, None), {"batch_ids": [], "samples": []})
