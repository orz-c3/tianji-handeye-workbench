"""Run from the project checkout with Isaac Sim python.bat."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

DEST = Path(__file__).resolve().parent
ROOT = DEST.parents[2]
sys.path.insert(0, str(ROOT))

from handeye.experiment import (HOLDOUT, measure, reprojection_rmse, run, save_image, write_json)
from handeye.isaac_scene import IsaacCamera
from handeye.kinematics import RobotModel
from experiments.robot_809 import ROBOT_809
from handeye.policies import Candidate

SEEDS = [7, 19, 42, 71, 101, 137, 256, 401, 731, 2023]
METHODS = ["information", "cvg25_grid"]
BUDGET = 12


def main():
    robot = RobotModel(robot_version=ROBOT_809)
    with IsaacCamera(headless=True, depth=True, robot_version=ROBOT_809) as camera:
        for index, seed in enumerate(SEEDS):
            unit = DEST / f"seed_{seed}"
            if (unit / "pair.json").is_file():
                continue
            summaries = {}
            for method in METHODS if index % 2 == 0 else reversed(METHODS):
                args = argparse.Namespace(method=method, backend="isaac-live", dataset=None,
                                          seed=seed, scene_seed=seed, budget=BUDGET, output=unit,
                                          robot_version=ROBOT_809.version)
                try:
                    directory = run(args, camera)
                except RuntimeError:
                    # Keep any completed diagnostic summary, including failed fits.
                    candidates = sorted(unit.glob(f"*_{method}/summary.json"))
                    if not candidates:
                        raise
                    directory = candidates[-1].parent
                summaries[method] = (directory.name, json.loads((directory / "summary.json").read_text(encoding="utf-8")))
            test_ids = np.random.default_rng(seed).permutation(40)[:HOLDOUT].tolist()
            assert all(result["heldout_ids"] == test_ids for _, result in summaries.values())
            poses = robot.candidates(count=40, seed=seed)
            common = unit / "shared_holdout"
            common.mkdir(exist_ok=True)
            tested, records = [], []
            for view_id in test_ids:
                q = poses[view_id]
                image, actual = camera.acquire(q)
                view = Candidate(view_id, q, actual)
                save_image(common / f"view_{view_id:03d}.png", image)
                record = {"view_id": view_id, "q": q.tolist(), "T_base_gripper": actual.tolist()}
                try:
                    obs = measure(view, image)
                except ValueError as exc:
                    record["failure"] = str(exc)
                else:
                    tested.append(obs)
                    record.update(image_points=obs.image_points.tolist(), object_points=obs.object_points.tolist(),
                                  corner_ids=obs.corner_ids.tolist())
                records.append(record)
            write_json(common / "measurements.json", records)
            rows = []
            for method, (folder, result) in summaries.items():
                rmse = None
                if result["T_gripper_camera"] is not None and result["T_base_board"] is not None:
                    rmse = reprojection_rmse(tested, np.array(result["T_gripper_camera"]),
                                             np.array(result["T_base_board"]))
                rows.append(dict(method=method, seed=seed, scene_seed=seed, budget=BUDGET,
                                 successful_acquisitions=result["successes"],
                                 translation_mm=result["translation_mm"], rotation_deg=result["rotation_deg"],
                                 shared_heldout_rmse_px=rmse, shared_heldout_successes=len(tested),
                                 run=folder))
            write_json(unit / "pair.json", rows)
            print("PAIR", seed, json.dumps(rows), flush=True)


if __name__ == "__main__":
    main()

