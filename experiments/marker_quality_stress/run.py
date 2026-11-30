"""Closed-loop robustness test of frozen post-capture ArUco quality weighting."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

import numpy as np

from experiments.board_factorial.generalization import heldout_frames
from experiments.board_factorial.generalization_scene import SCENARIOS
from experiments.board_factorial.policy import choose_variant
from experiments.board_factorial.pool import build_pool
from experiments.board_factorial.run import ROOT, SharedCamera, fingerprint, read, rgb, true_margin, write
from experiments.marker_image_quality.model import MODEL, corner_weights
from experiments.marker_image_quality.run import ARMS, BUDGET, METHOD, protocol as clean_protocol
from experiments.marker_quality.run import scene_geometry
from handeye.experiment import Episode, reprojection_rmse
from handeye.isaac_scene import IsaacCamera
from handeye.kinematics import RobotModel
from experiments.robot_809 import ROBOT_809
from handeye.vision import K, detect_corners, pose_error
from .conditions import CONDITIONS, degrade


SEEDS = (2101, 2111, 2129, 2131, 2137, 2141, 2143, 2153, 2161, 2179)
SEED_FIXTURE = {s: SCENARIOS[i % len(SCENARIOS)] for i, s in enumerate(SEEDS)}
DEFAULT_OUTPUT = ROOT / "results/tianji/marker_quality_stress/paired"


def protocol():
    from experiments.board_factorial.quality import MODEL as FRAME_MODEL

    config = clean_protocol(MODEL)
    for model in (MODEL, FRAME_MODEL):
        frozen = read(model)
        if set(SEEDS).intersection(frozen["training_seeds"] + frozen["validation_seeds"]):
            raise ValueError("Prospective seeds overlap a frozen model's source seeds")
    config.update(seeds=list(SEEDS), conditions=list(CONDITIONS),
                  seed_fixture={str(s): fixture for s, fixture in SEED_FIXTURE.items()},
                  run_order="baseline first if (condition index + seed index) is even",
                  contrast="weighted marker minus equal-weight baseline within seed and condition",
                  margins={"translation_mm": .005, "rotation_deg": .001, "heldout_rmse_px": .01},
                  interval="Within each condition use the two-sided 95% paired Student t interval over seeds. "
                           "For the pooled contrast average all prescribed conditions equally within each seed first.",
                  equivalence="Declare practical equivalence only when the entire two-sided 95% paired interval "
                              "lies strictly inside the corresponding margins. Flag missing endpoints, failed "
                              "trajectories and PnP detection rates separately; missing data cannot establish equivalence.",
                  primary={"metric": "translation_mm", "shots": BUDGET, "margin": .005},
                  capture="A clean Isaac render is shared for an exact wrist command within each seed. "
                          "Apply the selected condition before detection in training and holdout images. "
                          "Ground truth is used only by the image generator and for post-run scoring.")
    for path in (Path(__file__), Path(__file__).with_name("conditions.py")):
        config["code"][path.relative_to(ROOT).as_posix()] = fingerprint(path)
    return config


class DegradedSensor:
    """Produce measurements from a clean recorded frame, with access to scene truth confined here."""
    def __init__(self, truth, board, seed, condition, get_raw):
        self.truth, self.board = truth, board
        self.seed, self.condition, self.get_raw = seed, condition, get_raw

    def acquire(self, q):
        image, measured = self.get_raw(q)
        camera_board = np.linalg.solve(measured @ self.truth, self.board)
        return degrade(image, camera_board, self.condition, self.seed), measured


class RawTraining:
    """Resolve any fixed or annealed joint command via the shared per-seed raw image bank."""
    def __init__(self, sensor, directory):
        self.sensor, self.directory = sensor, directory
        directory.mkdir(parents=True, exist_ok=True)

    def acquire(self, q):
        key = sha256(np.asarray(q, dtype="<f8").tobytes()).hexdigest()[:32]
        image_path = self.directory / (key + ".png")
        metadata = self.directory / (key + ".json")
        if metadata.exists():
            record = read(metadata)
            if not np.array_equal(q, record["q"]) or record["rgb_sha256"] != fingerprint(image_path):
                raise ValueError(f"Bad raw command or RGB fingerprint for {key}")
            return rgb(image_path), np.asarray(record["T_measured"])
        if self.sensor is None:
            raise FileNotFoundError(image_path)
        from handeye.experiment import save_image
        image, measured = self.sensor.acquire(q)
        save_image(image_path, image)
        write(metadata, dict(q=q.tolist(), T_measured=measured.tolist(), rgb_sha256=fingerprint(image_path)))
        return image, measured


def paired_holdouts(sensor, robot, seed, condition, truth, board, raw_dir, directory):
    # Holding out the same commands across conditions allows evaluation in both image domains.
    if sensor is None and not (raw_dir / "manifest.json").exists():
        raise FileNotFoundError(raw_dir / "manifest.json")
    _, clean_test, _ = heldout_frames(sensor, robot, seed, raw_dir)
    raw_views = read(raw_dir / "manifest.json")["views"]
    by_q = {tuple(row["q"]): row for row in raw_views}

    def lookup(q):
        rec = by_q[tuple(q)]
        return rgb(raw_dir / rec["image"]), np.asarray(rec["T_measured"])

    if sensor is None and not (directory / "manifest.json").exists():
        raise FileNotFoundError(directory / "manifest.json")
    held, test, digest = heldout_frames(DegradedSensor(truth, board, seed, condition, lookup),
                                       robot, seed, directory)
    manifest = read(directory / "manifest.json")
    if any("raw_sha256" not in row for row in manifest["views"]):
        for row in manifest["views"]:
            row["raw_sha256"] = by_q[tuple(row["q"])]["rgb_sha256"]
        write(directory / "manifest.json", manifest)
    return held, test, digest, clean_test


def collect(camera, robot, condition, seed, arm, held_test, clean_test, digest, truth, board, raw_dir):
    episode = Episode(camera, BUDGET, seed, "board_reprojection",
                      observed_corner_weights=corner_weights if arm == "marker" else None)
    camera.keys.clear()
    rows, stop = [], None
    for attempt in range(1, BUDGET + 1):
        try:
            view, decision = choose_variant(METHOD, episode.pool.values(), episode.observations,
                                            episode.X, episode.Y, K, robot, seed=seed, attempt=attempt,
                                            full_board=False, attempted=episode.acquired_views)
        except ValueError as exc:
            if not str(exc).startswith(("No unattempted", "Bootstrap has no unattempted")):
                raise
            stop = str(exc)
            break
        episode.pool[view.id] = view
        row = episode.step(view.id)
        key = camera.keys[-1]
        frame_path = camera.directory / (key + ".json")
        metadata = read(frame_path)
        if "raw_sha256" not in metadata:
            metadata["raw_sha256"] = read(raw_dir / (key + ".json"))["rgb_sha256"]
            write(frame_path, metadata)
        t = r = e = clean_e = None
        if episode.X is not None:
            t, r = pose_error(episode.X, truth)
            e = reprojection_rmse(held_test, episode.X, episode.Y)
            clean_e = reprojection_rmse(clean_test, episode.X, episode.Y)
        count = row["corners"] if row["success"] else len(detect_corners(episode.last_image)[2])
        audit = {k: v for k, v in decision.items() if k != "candidate_scores"}
        rows.append(dict(**row, frame=key, corner_count=count, translation_mm=t, rotation_deg=r,
                         heldout_rmse_px=e, clean_heldout_rmse_px=clean_e, decision=audit,
                         actual_margin_px=true_margin(episode.acquired_views[-1], truth, board)))
    if len(set(camera.keys)) != len(rows):
        raise ValueError("Repeated acquisition within a trajectory")
    return dict(method=METHOD, arm=arm, full_board=False, condition=condition, fixture=SEED_FIXTURE[seed],
                seed=seed, budget=BUDGET, completed=len(rows) == BUDGET, stop_reason=stop, rows=rows,
                heldout_ids=camera.fixed_test_ids, usable_holdout_ids=[o.view.id for o in held_test],
                usable_clean_holdout_ids=[o.view.id for o in clean_test], holdout_sha256=digest)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    cli.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    cli.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    cli.add_argument("--replay", action="store_true", help="Recompute from stored measurements")
    args = cli.parse_args()
    trial = args.output.resolve()
    path = trial / "protocol.json"
    config = protocol()
    if args.replay:
        if read(path)["code"] != config["code"]:
            raise ValueError("Replay code or model differs from frozen experiment")
    elif path.exists():
        if read(path) != config:
            raise ValueError("Existing output has a different protocol")
    else:
        write(path, config)
    robot = RobotModel(robot_version=ROBOT_809)
    with (nullcontext(None) if args.replay else IsaacCamera(headless=True, depth=False, robot_version=ROBOT_809)) as sensor:
        for seed in args.seeds:
            fixture = SEED_FIXTURE[seed]
            truth, board = scene_geometry(trial / "fixtures", fixture, sensor)
            raw_dir = trial / "raw" / f"seed_{seed}"
            raw_training = RawTraining(sensor, raw_dir / "frames")
            pool = build_pool(robot, seed)
            for condition in args.conditions:
                directory = trial / condition / f"seed_{seed}"
                held, test, digest, clean = paired_holdouts(sensor, robot, seed, condition, truth, board,
                                                           raw_dir / "holdout", directory / "holdout")
                degraded = DegradedSensor(truth, board, seed, condition, raw_training.acquire)
                camera = SharedCamera(None if args.replay else degraded, directory / "frames", pool, held)
                order = ARMS if (CONDITIONS.index(condition) + SEEDS.index(seed)) % 2 == 0 else ARMS[::-1]
                for arm in order:
                    target = directory / arm / "run.json"
                    if args.replay and not target.is_file():
                        raise FileNotFoundError(target)
                    if args.replay or not target.exists():
                        print(f"RUN {condition} {seed} {arm}", flush=True)
                        result = collect(camera, robot, condition, seed, arm, test, clean, digest, truth, board,
                                         raw_training.directory)
                        write(target.with_name("replay.json") if args.replay else target, result)
                print(f"DONE {condition} {seed} holdout={len(test)}/{len(held)}", flush=True)


if __name__ == "__main__":
    main()
