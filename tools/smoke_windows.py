"""Verify the released ZIP in a fresh location without a system Python or Isaac."""
import argparse
from hashlib import file_digest
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def run_workbench(root):
    # This function executes in the packaged interpreter.
    import json
    import math
    import sys
    import tkinter as tk
    import time
    from unittest.mock import patch
    import cv2
    from handeye.gui import ExperimentWindow, METHODS
    from handeye.model_geometry import visual_parts
    from handeye.paired_report import REPORT
    from handeye.robot_versions import get_robot_version
    from my_policy import select_next

    assert callable(select_next)
    assert Path(sys.executable) == root / "runtime/python.exe"
    assert Path(cv2.__file__).is_relative_to(root)
    assert all(Path(entry).is_relative_to(root) for entry in sys.path)
    for version in ("696", "809"):
        model = get_robot_version(version)
        assert model.scene_path.is_file() and visual_parts(version)

    window = tk.Tk()
    window.withdraw()
    assert Path(window.tk.eval("info library")).resolve().is_relative_to(root)
    app = ExperimentWindow(window)
    assert app.selected_backend() == "pinhole", app.selected_backend()
    app.secondary.set(METHODS["depth_plane"])
    app.budget.set("8")
    app.validation_budget.set("3")
    errors = []
    window.report_callback_exception = lambda kind, error, tb: errors.append(str(error))
    try:
        with patch("tkinter.messagebox.showerror", side_effect=lambda title, msg: errors.append(msg)):
            app.run_button.invoke()
            deadline = time.monotonic() + 360
            while app.process is not None and not errors and time.monotonic() < deadline:
                window.update()
                time.sleep(.05)
            assert app.process is None, "GUI experiment timed out"
            assert not errors, errors
            assert app.completed and (app.completed / REPORT).stat().st_size
            config = json.loads((app.completed / "run_config.json").read_text(encoding="utf-8"))
            assert config["status"] == "completed"
            for method in app.selected_methods():
                summary = app.completed / next(iter(config["run_folders"].values()))[method] / "summary.json"
                result = json.loads(summary.read_text(encoding="utf-8"))
                assert result["method"] == method and len(result["T_gripper_camera"]) == 4
                for key in ("translation_mm", "rotation_deg", "heldout_rmse_px"):
                    assert math.isfinite(result[key]), (method, key, result[key])
            print("Portable Tk GUI, 696/809 meshes, RGB + RGB-D pinhole subprocess and report passed.")
    finally:
        if app.process is not None and app.process.poll() is None:
            app.process.kill()
            app.process.wait()
        window.destroy()


def check_archive(archive):
    with archive.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    expected = (archive.parent / "SHA256SUMS.txt").read_text(encoding="ascii").strip().split()
    assert expected == [digest, archive.name], "Published SHA-256 mismatch"
    with TemporaryDirectory(prefix="标定 smoke ") as temp:
        root = Path(temp).resolve()
        with ZipFile(archive) as bundle:
            bundle.extractall(root)
        assert (root / "启动手眼标定.cmd").is_file()
        system = Path(os.environ["SystemRoot"])
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("PYTHON", "TCL_", "TK_", "HAND_EYE_"))}
        env.update(PATH=os.pathsep.join(map(str, [system / "System32", system])),
                   ISAAC_SIM_PATH=str(root / "no-isaac"), MPLCONFIGDIR=str(root / "mpl-cache"))
        subprocess.run([str(root / "runtime/python.exe"), "-X", "utf8", str(Path(__file__).resolve()),
                        "--extracted", str(root)], cwd=root, env=env, check=True, timeout=450)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--archive", type=Path)
    inputs.add_argument("--extracted", type=Path)
    args = parser.parse_args()
    if args.archive:
        check_archive(args.archive.resolve())
    else:
        run_workbench(args.extracted.resolve())
