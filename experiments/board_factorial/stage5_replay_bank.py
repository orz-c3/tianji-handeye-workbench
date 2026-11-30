"""Expose the frozen validation RGB images and TCP measurements to the workbench replay."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from handeye.experiment import board_variant_pool
from handeye.kinematics import RobotModel
from experiments.robot_809 import ROBOT_809
from .online_trial import BASELINE
from .policy import ONLINE_METHOD


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "benchmarks/tianji/threshold_study/supplement/r_at_selected_start"
RAW = ROOT / "results/tianji/threshold_study/isaac"
DESTINATION = RAW.parent / "workbench_repro/captures"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def image_record(path, output, recorded):
    if sha256(path.read_bytes()).hexdigest() != recorded["rgb_sha256"]:
        raise ValueError(f"Invalid image fingerprint: {path}")
    return dict(image=Path(os.path.relpath(path, output)).as_posix(),
                T_measured=recorded["T_measured"], rgb_sha256=recorded["rgb_sha256"])


def convert(scene, seed, rule, robot, output):
    raw = RAW / scene / f"seed_{seed}"
    output = output / scene / f"seed_{seed}"
    views = {v.id: dict(id=v.id, role="board_variant", q=v.q.tolist(),
                        T_base_gripper=v.T_base_gripper.tolist()) for v in board_variant_pool(robot, seed)}
    holdout = read(raw / "holdout/manifest.json")
    held_hash = sha256()
    for rec in holdout["views"]:
        held_hash.update(json.dumps([rec["id"], rec["q"], rec["T_measured"]]).encode())
        held_hash.update(bytes.fromhex(rec["rgb_sha256"]))
        views[rec["id"]] = dict(id=rec["id"], role="holdout", q=rec["q"],
                                T_base_gripper=rec["T_base_gripper"],
                                **image_record(raw / "holdout" / rec["image"], output, rec))
    selected = {}
    cache = {}
    for arm, method in (("baseline", BASELINE), ("selected", ONLINE_METHOD)):
        log = read(raw / arm / "run.json")
        expected_rule = rule if arm == "selected" else {"p": None, "r": None}
        if (log["method"] != method or log["rule"] != expected_rule
                or log["holdout_sha256"] != held_hash.hexdigest()
                or len(log["rows"]) != log["budget"] or log["budget"] != 48):
            raise ValueError(f"Unexpected reference protocol: {raw / arm}")
        ids = []
        for attempt, command in enumerate(log["rows"], 1):
            key = command["frame"]
            if key not in cache:
                rec = read(raw / "frames" / f"{key}.json")
                if sha256(np.array(rec["q"], dtype="<f8").tobytes()).hexdigest()[:32] != key:
                    raise ValueError(f"Invalid joint command fingerprint: {raw}/{key}")
                cache[key] = (rec["q"], image_record(raw / "frames" / f"{key}.png", output, rec))
            q, image = cache[key]
            if 2000 <= command["view_id"] < 2192:
                view_id = command["view_id"] + 10000
            else:
                if command["view_id"] not in (100000 + attempt, 300000 + attempt):
                    raise ValueError(f"Unknown research view: {command['view_id']}")
                # The study records baseline IDs on the common stem. The workbench
                # assigns each method its own continuous ID even when poses coincide.
                view_id = (100000 if arm == "baseline" else 300000) + attempt
                views[view_id] = dict(id=view_id, role="annealed", method=method, q=q,
                                      T_base_gripper=robot.flange(np.asarray(q)).tolist())
            dest = views[view_id]
            if (command["attempt"] != attempt or command["q"] != q or q != dest["q"]
                    or not np.allclose(command["T_command"], dest["T_base_gripper"], rtol=0, atol=1e-12)):
                raise ValueError(f"Pose mismatch: {raw}/{arm} at {attempt}")
            dest.update(image)
            ids.append(view_id)
        selected[method] = ids
    if len(cache) != len(list((raw / "frames").glob("*.json"))):
        raise ValueError(f"Unexpected extra frame records: {raw}")
    raw_protocol = read(RAW / "online_protocol.json")
    if (raw_protocol["urdf_sha256"] != ROBOT_809.urdf_sha256
            or raw_protocol["appearance_sha256"] != ROBOT_809.appearance_sha256):
        raise ValueError("Robot model differs from the raw captures")
    manifest = dict(source="isaac-rtx", acquisition="method_comparison", partial_bank=True,
                    methods=list(selected), budget=48, seed=seed, **ROBOT_809.metadata(),
                    appearance=ROBOT_809.appearance_path.name, appearance_urdf_sha256=raw_protocol["appearance_sha256"],
                    # Workbench uses this list only for a completeness check. Episode
                    # obtains the next action from the freshly recomputed policy.
                    selected_by_method=selected, online_quality_rule=rule, holdout_ids=holdout["holdout_ids"],
                    stage5_scene=scene, stage5_holdout_sha256=held_hash.hexdigest(),
                    views=[views[i] for i in sorted(views)])
    output.mkdir(exist_ok=True, parents=True)
    (output / "truth.json").write_bytes((raw.parent / "truth.json").read_bytes())
    pending = output / "manifest.pending"
    pending.write_text(json.dumps(manifest, allow_nan=False), encoding="utf-8")
    pending.replace(output / "manifest.json")
    print(f"{scene} {seed}  {len(cache)} unique training images; {len(holdout['views'])} holdouts", flush=True)


def main():
    protocol = read(STUDY / "protocol.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    parser.add_argument("--scenes", nargs="+", choices=protocol["scenes"], default=protocol["scenes"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=protocol["validation_seeds"],
                        default=protocol["validation_seeds"])
    args = parser.parse_args()
    rule = read(STUDY / "validation_rules.json")["selected"]
    robot = RobotModel(robot_version=ROBOT_809)
    for scene in args.scenes:
        for seed in args.seeds:
            convert(scene, seed, rule, robot, args.output.resolve())


if __name__ == "__main__":
    main()
