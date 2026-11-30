"""Paired Isaac RGB pilot for the candidate orientation of the workbench's base CRV."""
import argparse
from itertools import permutations
from pathlib import Path

import numpy as np

from experiments.board_factorial.run import SharedCamera, fingerprint, read, rgb, true_margin, write
from handeye.crv_board_pose import choose
from handeye.experiment import CameraSource, Episode, measure, reprojection_rmse
from handeye.isaac_scene import IsaacCamera
from handeye.kinematics import RobotModel
from experiments.robot_809 import ROBOT_809
from handeye.policies import Candidate, project
from handeye.vision import BOARD_SIZE_M, K, cv2, detect_corners, pose_error
from .pool import paired_pools


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEEDS = (1103, 1109, 1117, 1123, 1129, 1151)
METHODS = ("joint", "center", "position_control")
BUDGET = 24
CHECKPOINTS = (12, 24)


def command(view):
    return dict(id=int(view.id), q=view.q.tolist(), T_base_gripper=view.T_base_gripper.tolist())


def train(source, seed):
    episode = Episode(source, BUDGET, seed, "board_reprojection")
    decisions = []
    for _ in range(BUDGET):
        selected, decision = choose(episode.pool.values(), episode.observations, episode.X, episode.Y, K)
        decisions.append(decision)
        episode.step(selected)
    if len(set(source.keys)) != BUDGET:
        raise ValueError("Training selected a repeated command")
    return episode, decisions


def evaluate_holdout(sensor, folder, held):
    source = SharedCamera(sensor, folder / "holdout_frames", held, [])
    usable, records = [], []
    for view in held:
        image, measured = source.capture(view)
        try:
            obs = measure(measured, image)
        except ValueError:
            valid, count = False, len(detect_corners(image)[2])
        else:
            usable.append(obs)
            valid, count = True, len(obs.corner_ids)
        records.append(dict(**command(view), frame=source.keys[-1], success=valid, corner_count=count))
    write(folder / "holdout.json", dict(views=records, usable_holdout_ids=[o.view.id for o in usable]))
    return usable


def evaluate_training(folder, seed, method, episode, decisions, held, truth, board):
    rows, checkpoints = [], {}
    center_point = np.array([[BOARD_SIZE_M[0] / 2, BOARD_SIZE_M[1] / 2, 0.]])
    for row, estimate, view, frame, decision in zip(episode.attempts, episode.estimates, episode.acquired_views,
                                                    episode.source.keys, decisions, strict=True):
        count = row["corners"] if row["success"] else len(detect_corners(rgb(folder/"frames"/(frame+".png")))[2])
        uv, depth = project(view.T_base_gripper, truth, board, center_point)
        offset = float(np.linalg.norm(uv[0] - K[:2, 2])) if depth[0] > 0 else None
        rows.append(dict(**row, frame=frame, decision=decision, corner_count=count,
                         board_center_offset_px=offset, actual_margin_px=true_margin(view, truth, board)))
        if row["attempt"] in CHECKPOINTS:
            X, Y = estimate if estimate is not None else (None, None)
            trans, rot = pose_error(X, truth) if X is not None else (None, None)
            error = reprojection_rmse(held, X, Y) if X is not None and held else None
            checkpoints[row["attempt"]] = dict(translation_mm=trans, rotation_deg=rot, heldout_rmse_px=error,
                                                successes=sum(r["success"] for r in rows),
                                                T_gripper_camera=None if X is None else X.tolist(),
                                                T_base_board=None if Y is None else Y.tolist())
    write(folder / method / "run.json", dict(seed=seed, method=method, budget=BUDGET, rows=rows,
                                             heldout_ids=[v.id for v in episode.test],
                                             usable_holdout_ids=[o.view.id for o in held], checkpoints=checkpoints))


def prepare_trial(output):
    source_files = [HERE/"run.py", HERE/"pool.py", ROOT/"experiments/board_factorial/run.py",
                    *(ROOT/"handeye"/name for name in ("kinematics.py", "experiment.py", "crv_board_pose.py",
                                                      "policies.py", "vision.py", "isaac_scene.py"))]
    protocol = dict(seeds=list(SEEDS), methods=list(METHODS), budget=BUDGET, checkpoints=list(CHECKPOINTS),
                    base_method="crv_board_pose", backend="Isaac RTX live", candidates=48, heldout_per_seed=6,
                    primary="paired center minus joint translation error (mm) at 24 attempted exposures",
                    controlled_contrast="center minus position_control at the same nominal optical centers",
                    secondary=["12-shot translation error", "rotation error", "heldout reprojection RMSE",
                               "successful PnP exposures", "measured visibility and detected corner counts"],
                    quality=False, annealing=False, full_board_constraint=False,
                    method_execution_order={str(s):list(o) for s,o in zip(SEEDS, permutations(METHODS), strict=True)},
                    model_id=ROBOT_809.model_id, urdf_sha256=ROBOT_809.urdf_sha256, appearance_sha256=ROBOT_809.appearance_sha256,
                    scene_sha256=fingerprint(ROBOT_809.scene_path),
                    source_sha256={p.relative_to(ROOT).as_posix():fingerprint(p) for p in source_files})
    path = output / "protocol.json"
    if path.exists() and read(path) != protocol:
        raise ValueError("Choose a fresh output folder for a different protocol or algorithm")
    write(path, protocol)
    robot = RobotModel(robot_version=ROBOT_809)
    for seed in SEEDS:
        path = output / f"seed_{seed}" / "pools.json"
        if not path.exists():
            baseline, aimed, diagnostics = paired_pools(robot, seed)
            controls = diagnostics.pop("position_control")
            write(path, dict(joint=[command(v) for v in baseline], center=[command(v) for v in aimed], position_control=controls,
                             diagnostics=diagnostics))
        print(f"POOL READY {seed}", flush=True)


def run_seed(output, sensor, seed, order):
    folder = output / f"seed_{seed}"
    catalog = read(folder / "pools.json")
    layout = CameraSource("pinhole", folder, seed, comparison=True, robot_version=ROBOT_809)
    held = [v for v in layout.views if v.id in layout.fixed_test_ids]
    expected = [command(v) for v in layout.views if v.id not in layout.fixed_test_ids]
    if any(len(catalog[m]) != 48 for m in METHODS) or len(held) != 6:
        raise ValueError("Incomplete candidate or validation command catalogue")
    for a, b in zip(catalog["joint"], expected, strict=True):
        if a["id"] != b["id"] or not np.allclose(a["q"], b["q"], atol=1e-10, rtol=0):
            raise ValueError("Joint baseline does not match the normal desktop workbench")
    training = {}
    for method in order:
        poses = [Candidate(r["id"], np.array(r["q"]), np.array(r["T_base_gripper"])) for r in catalog[method]]
        source = SharedCamera(sensor, folder / "frames", poses, held)
        training[method] = train(source, seed)
        print(f"TRAINED {seed} {method} {len(training[method][0].observations)}/{BUDGET}", flush=True)
    # All acquisition strategies finish before reading hidden geometry or any test image.
    truth, board = sensor.truth()
    write(folder / "truth.json", dict(T_gripper_camera=truth.tolist(), T_base_board=board.tolist()))
    usable = evaluate_holdout(sensor, folder, held)
    for method in order:
        episode, decisions = training[method]
        evaluate_training(folder, seed, method, episode, decisions, usable, truth, board)
    print(f"COMPLETE {seed} heldout {len(usable)}/6", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"results/tianji/crv_center_aim/pilot")
    parser.add_argument("--prepare-only", action="store_true", help="Generate the committed experiment protocol and IK pools")
    args = parser.parse_args()
    output = args.output.resolve()
    prepare_trial(output)
    if not args.prepare_only:
        with IsaacCamera(headless=True, depth=False, robot_version=ROBOT_809) as sensor:
            write(output/"runtime.json", dict(opencv=cv2.__version__, numpy=np.__version__))
            for seed, order in zip(SEEDS, permutations(METHODS), strict=True):
                run_seed(output, sensor, seed, order)


if __name__ == "__main__":
    main()
