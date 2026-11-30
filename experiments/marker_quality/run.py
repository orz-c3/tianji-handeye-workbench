"""Paired Isaac trial of per-marker recognition in quality-weighted, annealed CRV."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from experiments.board_factorial.generalization import heldout_frames
from experiments.board_factorial.generalization_scene import SCENARIOS, configure, fixture_poses
from experiments.board_factorial.policy import ANNEAL_STEPS, COOLING
from experiments.board_factorial.pool import build_pool
from experiments.board_factorial.quality import MODEL as QUALITY_MODEL
from experiments.board_factorial.run import ROOT, SharedCamera, fingerprint, read, run_cell, write
from handeye.isaac_scene import IsaacCamera
from handeye.kinematics import RobotModel
from experiments.robot_809 import ROBOT_809
from handeye.vision import cv2


SEEDS = (1601, 1607, 1609, 1613, 1619, 1621)
ARMS = ("baseline", "marker")
METHOD = "crv_board_pose_quality_anneal"
BUDGET = 48
CHECKPOINTS = (12, 24, 48)
DEFAULT_OUTPUT = ROOT / "results/tianji/marker_quality/paired"


def publish_protocol(trial, marker_model):
    for path in (QUALITY_MODEL, marker_model):
        model = read(path)
        used = set(model["training_seeds"]) | set(model["validation_seeds"])
        if not used.isdisjoint(SEEDS):
            raise ValueError(f"Experiment and model seeds overlap in {path}")
    sources = [Path(__file__), marker_model.with_name("model.py"), QUALITY_MODEL, marker_model,
               *(QUALITY_MODEL.with_name(s + ".py") for s in
                 ("policy", "pool", "run", "quality", "generalization", "generalization_scene")),
               *(ROOT / "handeye" / (s + ".py") for s in
                 ("experiment", "vision", "crv_board_pose", "kinematics", "isaac_scene", "policies"))]
    config = dict(method=METHOD, arms=list(ARMS), seeds=list(SEEDS), scenarios=list(SCENARIOS),
                  budget=BUDGET, checkpoints=list(CHECKPOINTS), full_board=False, candidates=192,
                  annealing_steps=ANNEAL_STEPS, cooling=COOLING, holdouts_per_block=6,
                  primary=dict(metric="translation_mm", shots=BUDGET),
                  secondary=["translation_mm at 12 and 24", "rotation_deg and heldout_rmse_px at 12, 24 and 48"],
                  contrast="marker minus baseline, paired by scene and seed",
                  interval="two-sided 95% Student t interval over seed-level means across the three scenes",
                  treatment="Redistribute the existing expected visible-corner information weight using "
                            "predicted recognition of each corner's adjacent ArUco markers",
                  run_order="baseline first if (scene index + seed index) is even, otherwise marker first",
                  opencv=cv2.__version__, numpy=np.__version__, scene_sha256=fingerprint(ROBOT_809.scene_path),
                  urdf_sha256=ROBOT_809.urdf_sha256, appearance_sha256=ROBOT_809.appearance_sha256,
                  code={p.relative_to(ROOT).as_posix(): fingerprint(p) for p in sources})
    dest = trial / "protocol.json"
    if dest.is_file():
        if read(dest) != config:
            raise ValueError("Saved protocol, runtime or source fingerprint differs from this run")
    else:
        write(dest, config)


def scene_geometry(trial, scene, sensor):
    path = trial / scene / "truth.json"
    if sensor is not None:
        meta = configure(sensor, scene)
        truth, board = sensor.truth()
        if not path.is_file():
            write(path, {**meta, "T_gripper_camera": truth.tolist(), "T_base_board": board.tolist()})
    saved = read(path)
    truth, board = (np.asarray(saved[k]) for k in ("T_gripper_camera", "T_base_board"))
    for transform, expected in zip((truth, board), fixture_poses(scene), strict=True):
        np.testing.assert_allclose(transform, expected, atol=1e-8, rtol=0)
    return truth, board


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    cli.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    cli.add_argument("--scenes", nargs="+", choices=SCENARIOS, default=SCENARIOS)
    cli.add_argument("--replay", action="store_true", help="Recompute decisions from saved RGB and measured poses")
    args = cli.parse_args()
    from .model import MODEL as marker_model, predict_corner_support

    trial = args.output.resolve()
    if args.replay:
        saved = read(trial / "protocol.json")
        # Replay may use a different OpenCV build. The coefficients and policy must match.
        for filename, expected in saved["code"].items():
            if fingerprint(ROOT / filename) != expected:
                raise ValueError(f"Replay input differs from the original for {filename}")
    else:
        publish_protocol(trial, marker_model)
    robot = RobotModel(robot_version=ROBOT_809)
    with (nullcontext(None) if args.replay else IsaacCamera(headless=True, depth=False, robot_version=ROBOT_809)) as camera:
        for scene in args.scenes:
            truth, board = scene_geometry(trial, scene, camera)
            for seed in args.seeds:
                directory = trial / scene / f"seed_{seed}"
                if args.replay and not (directory / "holdout/manifest.json").is_file():
                    raise FileNotFoundError(f"Missing original holdout set for {scene}, seed {seed}")
                held, test, digest = heldout_frames(camera, robot, seed, directory / "holdout")
                source = SharedCamera(camera, directory / "frames", build_pool(robot, seed), held)
                order = ARMS if (SCENARIOS.index(scene) + SEEDS.index(seed)) % 2 == 0 else ARMS[::-1]
                for arm in order:
                    dest = directory / arm / "run.json"
                    if args.replay and not dest.is_file():
                        raise FileNotFoundError(f"Missing original trajectory {dest}")
                    if args.replay or not dest.is_file():
                        print(f"RUN {scene} {seed} {arm}", flush=True)
                        callback = predict_corner_support if arm == "marker" else None
                        run_cell(robot, source, seed, METHOD, False, test, digest, truth, board, BUDGET,
                                 dest.with_name("replay.json") if args.replay else dest,
                                 corner_reliability=callback, arm=arm)
                print(f"DONE {scene} {seed} holdout={len(test)}/{len(held)}", flush=True)


if __name__ == "__main__":
    main()
