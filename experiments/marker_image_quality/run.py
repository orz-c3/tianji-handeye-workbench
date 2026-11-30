"""Compare post-capture ArUco image-quality weighting in closed-loop CRV calibration."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from experiments.board_factorial.generalization import heldout_frames
from experiments.board_factorial.generalization_scene import SCENARIOS
from experiments.board_factorial.policy import ANNEAL_STEPS, COOLING
from experiments.board_factorial.pool import build_pool
from experiments.board_factorial.quality import MODEL as FRAME_MODEL
from experiments.board_factorial.run import ROOT, SharedCamera, fingerprint, read, run_cell, write
from experiments.marker_quality.run import scene_geometry
from handeye.isaac_scene import IsaacCamera
from handeye.kinematics import RobotModel
from experiments.robot_809 import ROBOT_809
from handeye.vision import cv2


SEEDS = (1801, 1811, 1823, 1831, 1847, 1861)
ARMS = ("baseline", "marker")
METHOD = "crv_board_pose_quality_anneal"
BUDGET = 48
DEFAULT_OUTPUT = ROOT / "results/tianji/marker_image_quality/paired"


def protocol(model):
    for path in (FRAME_MODEL, model):
        frozen = read(path)
        if set(SEEDS).intersection(frozen["training_seeds"] + frozen["validation_seeds"]):
            raise ValueError(f"Acquisition seeds overlap historical model seeds in {path}")
    sources = [Path(__file__), model, model.with_name("model.py"), FRAME_MODEL,
               ROOT / "experiments/marker_quality/run.py", ROOT / "experiments/marker_quality/model.py",
               *(FRAME_MODEL.with_name(s + ".py") for s in
                 ("run", "policy", "pool", "quality", "generalization", "generalization_scene")),
               *(ROOT / "handeye" / (s + ".py") for s in
                 ("experiment", "crv_board_pose", "policies", "vision", "isaac_scene", "kinematics"))]
    return dict(method=METHOD, arms=list(ARMS), scenarios=list(SCENARIOS), seeds=list(SEEDS),
                budget=BUDGET, checkpoints=[12, 24, 48], holdouts_per_block=6, candidates=192,
                annealing_steps=ANNEAL_STEPS, cooling=COOLING, full_board=False,
                primary=dict(metric="translation_mm", shots=BUDGET),
                secondary=["translation_mm at 12 and 24", "rotation_deg and heldout_rmse_px at 12, 24 and 48"],
                contrast="marker minus baseline, paired by scene and seed",
                interval="two-sided 95% Student t interval over seed-level means across the three scenes",
                treatment="Observed decoded-marker image quality sets per-corner inverse variances in the "
                          "joint hand-eye and board reprojection fit, after the standard ChArUco/PnP acceptance.",
                candidate_quality="original frozen frame-level predictor, both arms",
                run_order="alternate the first arm with scene and seed indices",
                numpy=np.__version__, opencv=cv2.__version__, scene_sha256=fingerprint(ROBOT_809.scene_path),
                urdf_sha256=ROBOT_809.urdf_sha256, appearance_sha256=ROBOT_809.appearance_sha256,
                code={p.relative_to(ROOT).as_posix(): fingerprint(p) for p in sources})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    cli.add_argument("--scenes", nargs="+", choices=SCENARIOS, default=SCENARIOS)
    cli.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    cli.add_argument("--replay", action="store_true", help="Recompute decisions from the saved images")
    args = cli.parse_args()
    from .model import MODEL, corner_weights

    trial = args.output.resolve()
    config = protocol(MODEL)
    path = trial / "protocol.json"
    if args.replay:
        if read(path)["code"] != config["code"]:
            raise ValueError("Original policy, solver or quality models differ from the replay inputs")
    elif path.exists():
        if read(path) != config:
            raise ValueError("Existing experiment has a different protocol")
    else:
        write(path, config)
    robot = RobotModel(robot_version=ROBOT_809)
    with (nullcontext(None) if args.replay else IsaacCamera(headless=True, depth=False, robot_version=ROBOT_809)) as sensor:
        for scene in args.scenes:
            truth, board = scene_geometry(trial, scene, sensor)
            for seed in args.seeds:
                directory = trial / scene / f"seed_{seed}"
                if args.replay and not (directory / "holdout/manifest.json").exists():
                    raise FileNotFoundError(f"Missing original test images for {scene}/{seed}")
                held, test, digest = heldout_frames(sensor, robot, seed, directory / "holdout")
                source = SharedCamera(sensor, directory / "frames", build_pool(robot, seed), held)
                order = ARMS if (SCENARIOS.index(scene) + SEEDS.index(seed)) % 2 == 0 else ARMS[::-1]
                for arm in order:
                    target = directory / arm / "run.json"
                    if args.replay and not target.is_file():
                        raise FileNotFoundError(f"Missing original trajectory {target}")
                    if args.replay or not target.exists():
                        print(f"RUN {scene} {seed} {arm}", flush=True)
                        run_cell(robot, source, seed, METHOD, False, test, digest, truth, board, BUDGET,
                                 target.with_name("replay.json") if args.replay else target, arm=arm,
                                 observed_corner_weights=corner_weights if arm == "marker" else None)
                print(f"DONE {scene} {seed} holdout={len(test)}/{len(held)}", flush=True)


if __name__ == "__main__":
    main()
