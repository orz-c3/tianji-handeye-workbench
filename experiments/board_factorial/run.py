"""Paired online Isaac acquisition, with exact training-image reuse and historical holdouts."""
import argparse
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from handeye.experiment import Episode, measure, reprojection_rmse, save_image
from handeye.isaac_scene import IsaacCamera
from handeye.kinematics import RobotModel
from experiments.robot_809 import ROBOT_809
from handeye.policies import Candidate
from handeye.vision import BOARD_SIZE_M, IMAGE_SIZE, K, cv2, detect_corners, pose_error
from .policy import METHODS, choose_variant
from .pool import build_pool

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CENTER = ROOT / "benchmarks/tianji/crv_full_board_replication/paired_metrics.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def rgb(path):
    data = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(data, cv2.COLOR_BGR2RGB)


def holdout(folder, manifest):
    views = {v["id"]: v for v in manifest["views"]}
    digest = sha256()
    result = []
    for i in sorted(manifest["holdout_ids"]):
        v = views[i]
        assert v["role"] == "holdout"
        pose = v.get("T_measured", v["T_base_gripper"])
        digest.update(json.dumps([i, v["q"], pose]).encode())
        for key in ("image", "depth"):
            digest.update(sha256((folder / v[key]).read_bytes()).digest())
        result.append(Candidate(i, np.array(v["q"]), np.array(pose)))
    return result, digest.hexdigest()


def true_margin(view, truth, board):
    w, h = BOARD_SIZE_M
    pts = np.array([[0, 0, 0, 1], [w, 0, 0, 1], [w, h, 0, 1], [0, h, 0, 1]])
    xyz = (np.linalg.solve(view.T_base_gripper @ truth, board) @ pts.T)[:3].T
    if (xyz[:, 2] <= 0).any():
        raise ValueError("Training board crosses the camera plane")
    uv = (xyz @ K.T)[:, :2] / xyz[:, 2:]
    return float(np.minimum(uv, np.array(IMAGE_SIZE) - 1 - uv).min())


class SharedCamera:
    """Episode adapter. Cache a single rendered observation per seed and exact joint command."""
    grid_views = ()

    def __init__(self, sensor, directory, candidates, held):
        self.sensor = sensor
        self.directory = directory
        self.views = [*held, *candidates]
        self.fixed_test_ids = [v.id for v in held]
        self.test_commands = {tuple(v.q) for v in held}
        self.keys = []
        directory.mkdir(exist_ok=True, parents=True)

    def capture(self, view):
        if tuple(view.q) in self.test_commands:
            raise ValueError("Training command matches a heldout pose")
        key = sha256(np.asarray(view.q, dtype="<f8").tobytes()).hexdigest()[:32]
        image_path = self.directory / (key + ".png")
        metadata = self.directory / (key + ".json")
        if metadata.is_file():
            rec = read(metadata)
            if not np.array_equal(view.q, rec["q"]) or rec["rgb_sha256"] != fingerprint(image_path):
                raise ValueError(f"Invalid cached frame {key}")
            image, actual = rgb(image_path), np.array(rec["T_measured"])
        else:
            if self.sensor is None:
                raise FileNotFoundError(f"Missing recorded command {key}")
            image, actual = self.sensor.acquire(view.q)
            save_image(image_path, image)
            write(metadata, dict(q=view.q.tolist(), T_measured=actual.tolist(), rgb_sha256=fingerprint(image_path)))
        self.keys.append(key)
        return image, replace(view, T_base_gripper=actual)


def run_cell(robot, camera, seed, method, enabled, test, held_hash, truth, board, budget, destination,
             *, corner_reliability=None, arm=None, observed_corner_weights=None):
    episode = Episode(camera, budget, seed, "board_reprojection", observed_corner_weights=observed_corner_weights)
    camera.keys.clear()
    audit = []
    scoring_options = {} if corner_reliability is None else {"corner_reliability": corner_reliability}
    for attempt in range(1, budget + 1):
        command, decision = choose_variant(method, episode.pool.values(), episode.observations, episode.X,
                                           episode.Y, K, robot, seed=seed, attempt=attempt, full_board=enabled,
                                           attempted=episode.acquired_views, **scoring_options)
        episode.pool[command.id] = command
        episode.step(command.id)
        audit.append({k: v for k, v in decision.items() if k != "candidate_scores"})
    rows = []
    for record, estimate, view, key, decision in zip(episode.attempts, episode.estimates, episode.acquired_views,
                                                     camera.keys, audit, strict=True):
        t = r = e = None
        if estimate is not None:
            X, Y = estimate
            t, r = pose_error(X, truth)
            e = reprojection_rmse(test, X, Y)
        corners = record["corners"] if record["success"] else len(detect_corners(rgb(camera.directory / (key+".png")))[2])
        rows.append(dict(**record, decision=decision, frame=key, corner_count=corners,
                         actual_margin_px=true_margin(view, truth, board), translation_mm=t,
                         rotation_deg=r, heldout_rmse_px=e))
    if len(set(camera.keys)) != budget:
        raise ValueError("Repeated training command")
    result = dict(method=method, full_board=enabled, seed=seed, rows=rows,
                  heldout_ids=camera.fixed_test_ids, usable_holdout_ids=[o.view.id for o in test],
                  holdout_sha256=held_hash)
    if arm is not None:
        result["arm"] = arm
    write(destination, result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--replay", action="store_true", help="Re-run saved commands with the desktop Python environment")
    p.add_argument("--seeds", nargs="+", type=int)
    args = p.parse_args()
    center = read(CENTER)
    seeds = args.seeds or center["seeds"]
    if not set(seeds) <= set(center["seeds"]) or len(set(seeds)) != len(seeds):
        p.error("Seeds must be unique, paired centre-workflow seeds")
    trial = args.output.resolve()
    budget = center["budget"]
    references = [ROOT / name for name in center["trials"]]
    configs = [read(f / "run_config.json") for f in references]
    metadata = dict(budget=budget, methods=METHODS, reference_trials=center["trials"], center_sha256=fingerprint(CENTER),
                    scene_sha256=fingerprint(ROBOT_809.scene_path), urdf=ROBOT_809.urdf_sha256, appearance=ROBOT_809.appearance_sha256,
                    code={p.name:fingerprint(p) for p in [HERE/"policy.py", HERE/"pool.py", HERE/"quality.py",
                          HERE/"quality_model.json", HERE/"run.py", ROOT/"handeye/experiment.py",
                          ROOT/"handeye/crv_board_pose.py", ROOT/"handeye/vision.py"]})
    config_path = trial / "protocol.json"
    if config_path.exists():
        if read(config_path) != json.loads(json.dumps(metadata)):
            raise ValueError("Trial protocol or source fingerprint changed. Use a new output folder.")
    elif args.replay:
        raise ValueError("Missing saved experiment")
    else:
        write(config_path, metadata)

    robot = RobotModel(robot_version=ROBOT_809)
    with (nullcontext(None) if args.replay else IsaacCamera(headless=True, depth=False, robot_version=ROBOT_809)) as sensor:
        for seed_index, seed in enumerate(seeds):
            banks = [f / "captures" / f"seed_{seed}" for f in references]
            manifests = [read(b / "manifest.json") for b in banks]
            for cfg, b, m in zip(configs, banks, manifests, strict=True):
                if (cfg["manifests_sha256"][str(seed)] != fingerprint(b / "manifest.json")
                        or m["urdf_sha256"] != ROBOT_809.urdf_sha256 or m["appearance_urdf_sha256"] != metadata["appearance"]):
                    raise ValueError(f"Incompatible reference manifest for {seed}")
            held, hold_hash = holdout(banks[0], manifests[0])
            if hold_hash != holdout(banks[1], manifests[1])[1]:
                raise ValueError("Reference holdout hashes differ")
            truth_dict = read(banks[0]/"truth.json")
            truth, board = (np.array(truth_dict[k]) for k in ("T_gripper_camera", "T_base_board"))
            if sensor is not None:
                for actual, expected in zip(sensor.truth(), (truth, board)):
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)
            by_id = {v["id"]:v for v in manifests[0]["views"]}
            test = []
            for v in held:
                try:
                    obs = measure(v, rgb(banks[0] / by_id[v.id]["image"]))
                except ValueError:
                    continue
                test.append(obs)
            expected = read(references[0] / configs[0]["run_folders"][str(seed)]["crv2023"] / "summary.json")
            usable_ids = set(expected["heldout_ids"]) - {s["id"] for s in expected["heldout_failures"]}
            if usable_ids != {o.view.id for o in test}:
                raise ValueError(f"Different heldout detections on seed {seed}")
            directory = trial / f"seed_{seed}"
            source = SharedCamera(sensor, directory / "frames", build_pool(robot, seed), held)
            order = [(m, on) for m in METHODS for on in (False, True)]
            rng = np.random.default_rng([seed, 8831])
            for i in rng.permutation(len(order)):
                method, enabled = order[i]
                dest = directory / ("on" if enabled else "off") / method / "run.json"
                print(f"SEED {seed_index+1}/{len(seeds)} {seed} {method} full_board={enabled}", flush=True)
                if args.replay:
                    run_cell(robot, source, seed, method, enabled, test, hold_hash, truth, board, budget,
                             dest.with_name("replay.json"))
                elif not dest.is_file():
                    run_cell(robot, source, seed, method, enabled, test, hold_hash, truth, board, budget, dest)
            print(f"COMPLETE {seed}", flush=True)


if __name__ == "__main__":
    main()
