"""Cold-start paired CRV + annealing experiments. A rule sees only its own preceding frames."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

import numpy as np

from handeye.experiment import Episode, reprojection_rmse
from handeye.isaac_scene import IsaacCamera
from handeye.kinematics import RobotModel
from handeye.policies import Candidate
from handeye.robot_versions import ROBOT_VERSIONS, get_robot_version
from handeye.vision import K, cv2, pose_error, render_board
from .generalization import heldout_frames
from .generalization_scene import SCENARIOS, configure, fixture_poses
from .online_quality import OnlineQuality
from .policy import ONLINE_METHOD, choose_variant
from .pool import build_pool
from .run import HERE, ROOT, SharedCamera, fingerprint, read, write


BASELINE = "crv_board_pose_anneal"
SHADOW = {"p": None, "r": None}


class PinholeCamera:
    """Fast protocol check. Use deterministic noise per commanded pose in each scene/seed."""

    def __init__(self, robot, scene, seed):
        self.robot = robot
        self.truth, self.board = fixture_poses(scene)
        self.seed = seed
        self.scene = scene

    def acquire(self, q):
        entropy = np.frombuffer(sha256(np.asarray(q, dtype="<f8").tobytes()).digest(), dtype="<u4")
        rng = np.random.default_rng([self.seed, *entropy.tolist()])
        tcp = self.robot.flange(q)
        image = render_board(np.linalg.solve(tcp @ self.truth, self.board), rng)
        if self.scene == "remount_dim":
            image = np.rint(image * .7).astype(np.uint8)
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB), tcp


def protocol(directory, backend, budget, robot_version="809"):
    model = get_robot_version(robot_version)
    files = [
        HERE / f"{name}.py" for name in
        ("online_trial", "online_quality", "policy", "pool", "generalization", "generalization_scene", "run")
    ]
    files += [ROOT / "handeye" / f"{name}.py" for name in
              ("experiment", "crv_board_pose", "isaac_scene", "vision", "kinematics")]
    data = dict(backend=backend, budget=budget, full_board=False, holdout_count=6,
                **model.metadata(), scene_sha256=fingerprint(model.scene_path),
                appearance_sha256=model.appearance_sha256, cv2=cv2.__version__,
                source_hashes={path.relative_to(ROOT).as_posix(): fingerprint(path) for path in files})
    path = directory / "online_protocol.json"
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Existing run uses a different backend, budget, or implementation: {path}")
    else:
        write(path, data)


def save_truth(folder, scene, sensor, backend):
    if sensor is not None and backend == "isaac":
        metadata = configure(sensor, scene)
        truth, board = sensor.truth()
    else:
        truth, board = fixture_poses(scene)
        metadata = dict(scenario=scene)
    metadata.update(T_gripper_camera=truth.tolist(), T_base_board=board.tolist())
    path = folder / scene / "truth.json"
    if path.is_file():
        saved = read(path)
        for key in ("T_gripper_camera", "T_base_board"):
            np.testing.assert_allclose(saved[key], metadata[key], atol=1e-8, rtol=0)
    else:
        write(path, metadata)
    return truth


def run_arm(robot, camera, test, truth, metadata, rule, baseline):
    """Replay the common stem, then select all subsequent commands from this arm's own data."""
    seed, budget = metadata["seed"], metadata["budget"]
    episode = Episode(camera, budget, seed, "board_reprojection")
    model = OnlineQuality(rule, baseline=baseline is None)
    rows = []
    camera.keys.clear()
    first_active = first_divergence = None
    for attempt in range(1, budget + 1):
        stem = baseline is not None and not any(model.active.values())
        if stem:
            ref = baseline["rows"][attempt - 1]
            # Only the already-selected command at this time is exposed to the episode.
            command = Candidate(ref["view_id"], np.asarray(ref["q"]), np.asarray(ref["T_command"]))
            decision = ref["decision"]
        else:
            active = baseline is not None
            if active and first_active is None:
                first_active = attempt
            command, decision = choose_variant(
                ONLINE_METHOD if active else BASELINE,
                episode.pool.values(), episode.observations, episode.X, episode.Y, K, robot,
                seed=seed, attempt=attempt, full_board=False, attempted=episode.acquired_views,
                quality=model.predict if active else None)
            decision = {key: val for key, val in decision.items() if key != "candidate_scores"}

        before = model.before(command, episode.X, episode.Y, K)
        episode.pool[command.id] = command
        record = episode.step(command.id)
        online = model.after(before, record["success"], record["corners"],
                             measured_tcp=episode.acquired_views[-1].T_base_gripper)
        row = dict(**record, q=command.q.tolist(), T_command=command.T_base_gripper.tolist(),
                   decision=decision, online=online, frame=camera.keys[-1])
        if stem and (row["frame"], row["success"], row["corners"]) != (
                ref["frame"], ref["success"], ref["corners"]):
            raise ValueError(f"Common stem differs at {metadata}, attempt {attempt}")
        rows.append(row)
    # Labels from independent held-out images and simulator truth are for evaluation only.
    for i, (row, estimate) in enumerate(zip(rows, episode.estimates, strict=True)):
        translation = rotation = reprojection = None
        if estimate is not None:
            X, Y = estimate
            translation, rotation = pose_error(X, truth)
            reprojection = reprojection_rmse(test, X, Y)
        row.update(translation_mm=translation, rotation_deg=rotation, heldout_rmse_px=reprojection)
        if baseline is not None and first_divergence is None and row["frame"] != baseline["rows"][i]["frame"]:
            first_divergence = i + 1
    if len(set(camera.keys)) != budget:
        raise ValueError(f"Repeated training command in {metadata}")
    if first_divergence is not None and (first_active is None or first_divergence < first_active):
        raise ValueError(f"Branch diverged before its gate: {metadata}")
    return dict(**metadata, rule=rule, rows=rows, first_active_selection=first_active,
                first_different_selection=first_divergence)


def get_arm(destination, robot, camera, test, truth, common, name, rule, baseline):
    metadata = dict(**common, arm=name, method=BASELINE if baseline is None else ONLINE_METHOD)
    path = destination / name / "run.json"
    if path.exists():
        saved = read(path)
        if (any(saved.get(key) != value for key, value in metadata.items())
                or saved.get("rule") != rule or len(saved["rows"]) != common["budget"]):
            raise ValueError(f"Saved arm configuration differs: {path}")
        return saved
    result = run_arm(robot, camera, test, truth, metadata, rule, baseline)
    write(path, result)
    print(f"DONE {common['scene']} seed={common['seed']} arm={name} "
          f"active={result['first_active_selection']} diverged={result['first_different_selection']}",
          flush=True)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--backend", choices=("isaac", "pinhole"), default="isaac")
    cli.add_argument("--robot-version", choices=ROBOT_VERSIONS, default="809",
                     help="DAX-mounted Marvin arm used throughout this experiment (default: 809)")
    cli.add_argument("--seeds", nargs="+", type=int, required=True)
    cli.add_argument("--scenes", nargs="+", choices=SCENARIOS, default=SCENARIOS)
    cli.add_argument("--budget", type=int, default=48, choices=range(1, 49), metavar="1..48")
    cli.add_argument("--rules", type=Path, help="JSON map of candidate names to thresholds for both p and r")
    cli.add_argument("--replay", action="store_true", help="Require existing images for every command")
    args = cli.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        cli.error("Seeds must be unique and nonnegative")
    rules = read(args.rules) if args.rules else {}
    for name, rule in rules.items():
        if not name or not all(c.isalnum() or c in "_-" for c in name) or name in {"baseline", "frames", "holdout"}:
            cli.error(f"Invalid or reserved arm name {name!r}")
        if not isinstance(rule, dict) or set(rule) != {"p", "r"}:
            cli.error(f"Expected p and r rules for arm {name}")
        OnlineQuality(rule)
    directory = args.output.resolve()
    model = get_robot_version(args.robot_version)
    protocol(directory, args.backend, args.budget, model)
    robot = RobotModel(robot_version=model)
    with (IsaacCamera(headless=True, depth=False, robot_version=model) if args.backend == "isaac" and not args.replay
          else nullcontext(None)) as sensor:
        for scene in args.scenes:
            truth = save_truth(directory, scene, sensor, args.backend)
            for seed in args.seeds:
                destination = directory / scene / f"seed_{seed}"
                camera = PinholeCamera(robot, scene, seed) if args.backend == "pinhole" and not args.replay else sensor
                if args.replay and not (destination / "holdout" / "manifest.json").is_file():
                    raise FileNotFoundError(f"No held-out capture for replay: {destination}")
                held, test, digest = heldout_frames(camera, robot, seed, destination / "holdout")
                source = SharedCamera(camera, destination / "frames", build_pool(robot, seed), held)
                common = dict(**model.metadata(), seed=seed, scene=scene, budget=args.budget, backend=args.backend,
                              holdout_sha256=digest, usable_holdout_ids=[obs.view.id for obs in test])
                baseline = get_arm(destination, robot, source, test, truth, common, "baseline", SHADOW, None)
                for name, rule in rules.items():
                    get_arm(destination, robot, source, test, truth, common, name, rule, baseline)


if __name__ == "__main__":
    main()
