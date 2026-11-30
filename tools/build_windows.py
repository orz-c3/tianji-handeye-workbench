"""Build a relocatable Windows x64 workbench from a full python.org installation."""
import argparse
from hashlib import file_digest
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
NAME = "Tianji-HandEye-Workbench-Windows-x64"
LOCK = ROOT / "tools/windows-x64.lock"


def copy_runtime(runtime):
    base = Path(sys.base_prefix)
    runtime.mkdir()
    for name in ("python.exe", "python312.dll", "python3.dll", "LICENSE.txt"):
        shutil.copy2(base / name, runtime)
    shutil.copytree(base / "DLLs", runtime / "DLLs", ignore=shutil.ignore_patterns("_test*"))
    shutil.copytree(base / "Lib", runtime / "Lib", ignore=shutil.ignore_patterns(
        "site-packages", "__pycache__", "*.pyc", "test", "tests", "idlelib", "ensurepip"))
    for name in ("tcl8", "tcl8.6", "tk8.6"):
        shutil.copytree(base / "tcl" / name, runtime / "tcl" / name)

    # App-local C++ redistributables cover native extensions on clean Windows.
    roots = [Path(os.environ[name]) for name in ("ProgramFiles", "ProgramFiles(x86)")]
    redists = [path for root in roots for path in root.glob(
        "Microsoft Visual Studio/*/*/VC/Redist/MSVC/*/x64/Microsoft.VC*.CRT")]
    if not redists:
        raise RuntimeError("Building requires the x64 Visual C++ redistributables from VS Build Tools.")
    redist = max(redists, key=lambda path: tuple(map(int, path.parents[1].name.split("."))))
    for library in redist.glob("*.dll"):
        shutil.copy2(library, runtime)

    # Resolve application and site-packages from this executable, including GUI
    # child processes. Machine-wide Python paths must never supply dependencies.
    (runtime / "python312._pth").write_text(
        "..\n.\nDLLs\nLib\nLib/site-packages\n", encoding="ascii")
    subprocess.run([sys.executable, "-m", "pip", "--disable-pip-version-check", "install",
                    "--only-binary=:all:", "--require-hashes", "--no-compile",
                    "--target", str(runtime / "Lib/site-packages"), "-r", str(LOCK)], check=True)


def copy_application(stage):
    files = ["README.md", "my_policy.py", "requirements.txt", "启动手眼标定.cmd",
             "Open_HandEye_Isaac.cmd", "third_party/cvg25/LICENSE", "handeye/board.png", "docs/workbench.png",
             "experiments/board_factorial/online_quality.py", "experiments/board_factorial/policy.py",
             "experiments/board_factorial/pool.py", "experiments/board_factorial/quality.py",
             "experiments/board_factorial/quality_model.json", "experiments/marker_quality/model.py",
             "experiments/marker_image_quality/model.py"]
    for relative in files:
        path = stage / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, path)
    for pattern in ("handeye/*.py", "handeye/*.json", "Tianji/*.urdf",
                    "Tianji/*.usda", "Tianji/*.usdc", "archive/**/*.md", "archive/**/*.py", "archive/**/*.ps1"):
        for source in ROOT.glob(pattern):
            if source.name.startswith("test_"):
                continue
            path = stage / source.relative_to(ROOT)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, path)
    for directory in ("Tianji/meshes", "Tianji/appearance"):
        shutil.copytree(ROOT / directory, stage / directory)


def build(output):
    if (platform.system(), platform.machine(), sys.version_info[:2]) != ("Windows", "AMD64", (3, 12)):
        raise RuntimeError("Use Windows x64 with 64-bit CPython 3.12 and Tcl/Tk installed.")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="tianji-build-", dir=output) as tmp:
        stage = Path(tmp) / "workbench"
        stage.mkdir()
        copy_application(stage)
        copy_runtime(stage / "runtime")
        archive = Path(tmp) / f"{NAME}.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=6) as bundle:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    bundle.write(path, path.relative_to(stage))
        with archive.open("rb") as handle:
            digest = file_digest(handle, "sha256").hexdigest()
        archive.replace(output / archive.name)
        manifest = Path(tmp) / "SHA256SUMS.txt"
        manifest.write_bytes(f"{digest}  {archive.name}\n".encode("ascii"))
        manifest.replace(output / manifest.name)
    print(f"{output / archive.name}  sha256={digest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    build(parser.parse_args().output.resolve())
