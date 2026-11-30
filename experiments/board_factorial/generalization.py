"""Prospective comparison of frozen quality-only and annealed policies at three budgets."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from handeye.experiment import measure, save_image
from handeye.isaac_scene import IsaacCamera
from handeye.kinematics import RobotModel
from experiments.robot_809 import ROBOT_809
from handeye.policies import Candidate
from handeye.vision import cv2
from .generalization_scene import SCENARIOS, configure
from .pool import build_pool
from .policy import QUALITY_METHODS
from .run import HERE, ROOT, SharedCamera, fingerprint, read, rgb, run_cell, write

SEEDS = (1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063, 1069)
BUDGET = 48


def heldout_frames(sensor, robot, seed, directory):
    # Independent joint commands; shared across the four policies and all three scenes.
    poses = robot.candidates(6, np.random.SeedSequence([seed, 7823]))
    manifest = directory / "manifest.json"
    if not manifest.exists():
        directory.mkdir(exist_ok=True, parents=True)
        views = []
        for i, q in enumerate(poses):
            frame, measured = sensor.acquire(q)
            image = f"test_{i}.png"
            save_image(directory / image, frame)
            views.append(dict(id=i, q=q.tolist(), T_base_gripper=robot.flange(q).tolist(),
                              T_measured=measured.tolist(), image=image, rgb_sha256=fingerprint(directory/image)))
        write(manifest, dict(holdout_ids=list(range(6)), views=views))
    views = read(manifest)["views"]
    digest = sha256()
    held, test = [], []
    for i, (rec, q) in enumerate(zip(views, poses, strict=True)):
        path = directory / rec["image"]
        if i != rec["id"] or not np.array_equal(q, rec["q"]) or fingerprint(path) != rec["rgb_sha256"]:
            raise ValueError(f"Inconsistent heldout capture {path}")
        digest.update(json.dumps([i, rec["q"], rec["T_measured"]]).encode())
        digest.update(bytes.fromhex(rec["rgb_sha256"]))
        view = Candidate(i, q, np.array(rec["T_measured"]))
        held.append(view)
        try:
            obs = measure(view, rgb(path))
        except ValueError:
            continue
        test.append(obs)
    return held, test, digest.hexdigest()


def publish_protocol(root):
    files = [HERE / (s+".py") for s in ("pool", "policy", "quality", "run", "generalization_scene", "generalization")]
    files.extend([HERE/"quality_model.json", ROOT/"handeye/crv_board_pose.py",
                  ROOT/"handeye/experiment.py", ROOT/"handeye/vision.py"])
    frozen = read(HERE/"quality_model.json")
    assert set(SEEDS).isdisjoint(frozen["training_seeds"] + frozen["validation_seeds"])
    protocol = dict(seeds=list(SEEDS), methods=list(QUALITY_METHODS), scenarios=list(SCENARIOS), budget=BUDGET,
                    checkpoints=[12, 24, 48], primary="paired mean translation error, mm",
                    exploratory_target=dict(translation_mm=0.05, rotation_deg=.01),
                    holdouts_per_block=6, opencv=cv2.__version__, scene_sha256=fingerprint(ROBOT_809.scene_path), urdf_sha256=ROBOT_809.urdf_sha256,
                    appearance_sha256=ROBOT_809.appearance_sha256, code={p.name:fingerprint(p) for p in files})
    path = root/"protocol.json"
    if path.exists():
        if read(path) != protocol:
            raise ValueError("Existing trial was produced with a different protocol or algorithm")
    else:
        write(path, protocol)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    trial = args.output.resolve()
    publish_protocol(trial)
    robot = RobotModel(robot_version=ROBOT_809)
    with IsaacCamera(headless=True, depth=False, robot_version=ROBOT_809) as camera:
        for scene_index, scene in enumerate(SCENARIOS):
            meta = configure(camera, scene)
            truth, board = camera.truth()
            path = trial/scene/"truth.json"
            current = dict(**meta)
            current.update(T_gripper_camera=truth.tolist(), T_base_board=board.tolist())
            if path.exists():
                old = read(path)
                for key in ("T_gripper_camera", "T_base_board"):
                    np.testing.assert_allclose(old[key], current[key], rtol=0, atol=1e-8)
            else:
                write(path, current)
            for seed in SEEDS:
                directory = trial/scene/f"seed_{seed}"
                held, test, digest = heldout_frames(camera, robot, seed, directory/"holdout")
                pool = build_pool(robot, seed)
                source = SharedCamera(camera, directory/"frames", pool, held)
                cells = [(m, on) for m in QUALITY_METHODS for on in (False, True)]
                for i in np.random.default_rng([seed, scene_index, 1597]).permutation(4):
                    method, on = cells[i]
                    dest = directory/("on" if on else "off")/method/"run.json"
                    if not dest.is_file():
                        print(f"RUN {scene} {seed} {method} full_board={on}", flush=True)
                        run_cell(robot, source, seed, method, on, test, digest, truth, board, BUDGET, dest)
                print(f"DONE {scene} {seed} heldout={len(test)}/6", flush=True)


if __name__ == "__main__":
    main()
