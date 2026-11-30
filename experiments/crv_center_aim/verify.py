"""Replay base CRV decisions and reconstruct the paired pilot from saved RTX frames."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.board_factorial.generalization_verify import FK_TOLERANCE, OUTLINE, rigid_pose
from experiments.board_factorial.verify import METRICS, TOLERANCE, detect, read
from handeye.crv_board_pose import choose, refine
from handeye.experiment import fit, reprojection_rmse
from handeye.kinematics import RobotModel
from experiments.robot_809 import ROBOT_809
from handeye.policies import Candidate, project
from handeye.vision import BOARD_SIZE_M, IMAGE_SIZE, K, cv2, pose_error

METHODS = ("joint", "center", "position_control")
CHECKPOINTS = (12, 24)
SEEDS = (1103, 1109, 1117, 1123, 1129, 1151)
BOARD_CENTER = [[BOARD_SIZE_M[0] / 2, BOARD_SIZE_M[1] / 2, 0]]


def require(condition, context):
    if not condition:
        raise ValueError(str(context))


def load_observation(directory, key, command, robot):
    metadata = read(directory / (key + ".json"))
    raw = (directory / (key + ".png")).read_bytes()
    require(sha256(raw).hexdigest() == metadata["rgb_sha256"], directory / key)
    require(sha256(np.asarray(command.q, dtype="<f8").tobytes()).hexdigest()[:32] == key, key)
    np.testing.assert_allclose(command.q, metadata["q"], atol=1e-10, rtol=0)
    measured = rigid_pose(metadata["T_measured"])
    fk_error = float(np.abs(robot.flange(command.q) - measured).max())
    require(fk_error <= FK_TOLERANCE, f"Measured TCP differs from FK for {key}: {fk_error}")
    obs, corners = detect(raw, Candidate(command.id, command.q, measured))
    return obs, corners, measured, fk_error


def verify_holdout(directory, seed, robot):
    manifest = read(directory / "holdout.json")
    ids = np.random.default_rng(seed).permutation(40)[:6].tolist()
    views = {r["id"]: r for r in manifest["views"]}
    require(len(manifest["views"]) == 6 and set(views) == set(ids), directory / "holdout.json")
    all_q = robot.candidates(40, seed)
    observations, commands = [], []
    for i in ids:
        row = views[i]
        q = all_q[i]
        tcp = robot.flange(q)
        np.testing.assert_allclose(q, row["q"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(tcp, row["T_base_gripper"], atol=1e-9, rtol=0)
        obs, corners, _, _ = load_observation(directory / "holdout_frames", row["frame"], Candidate(i, q, tcp), robot)
        require(corners == row["corner_count"] and (obs is not None) == row["success"], row)
        if obs is not None:
            observations.append(obs)
        commands.append(q)
    require(sorted(o.view.id for o in observations) == sorted(manifest["usable_holdout_ids"]), ids)
    return ids, observations, np.stack(commands)


def load_pool(records, seed, method, robot, holdout_q):
    pool = {}
    native = robot.candidates(48, np.random.SeedSequence([seed, 8317])) if method == "joint" else None
    for row in records:
        i = row["id"]
        q = np.asarray(row["q"], dtype=float)
        tcp = rigid_pose(row["T_base_gripper"])
        require(q.shape == (7,) and np.isfinite(q).all() and
                (q >= robot.limits[:, 0]).all() and (q <= robot.limits[:, 1]).all(), (seed, method, i))
        require(np.min(np.max(np.abs(holdout_q - q), axis=1)) > 1e-7, "Holdout command in training pool")
        np.testing.assert_allclose(tcp, robot.flange(q), atol=1e-9, rtol=0)
        if native is not None:
            np.testing.assert_allclose(q, native[i - 2000], atol=1e-10, rtol=0)
        pool[i] = Candidate(i, q, tcp)
    require(len(records) == 48 and set(pool) == set(range(2000, 2048)), "Incomplete candidate catalogue")
    require(len({tuple(c.q) for c in pool.values()}) == 48, "Repeated candidate command")
    return pool


def verify_geometry(arms, diagnostics, robot, truth):
    mount = np.eye(4)
    mount[:3, 3] = [.015, -.10, .08]
    center = np.array([1.125, .143, .530])
    up = np.array([0., 0., 1.])
    np.testing.assert_allclose(diagnostics["nominal_target_base_m"], center, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(diagnostics["nominal_mount"], mount)
    np.testing.assert_array_equal(diagnostics["camera_up_base"], up)
    camera_poses = {}
    # Reapply the workbench's physical envelope and nominal FOV to every arm.
    corners = np.column_stack((np.full(4, center[0]), .243 - OUTLINE[:, 0], .605 - OUTLINE[:, 1]))
    for method in METHODS:
        commands = [arms[method][i] for i in range(2000, 2048)]
        joints = np.stack([v.q for v in commands])
        lower = np.maximum(robot.limits[:, 0], [-.95, -1.45, -.95, -1.85, -.85, -.9, -.85])
        upper = np.minimum(robot.limits[:, 1], [.95, -.40, .95, -.55, .85, .9, .85])
        require(((joints >= lower) & (joints <= upper)).all(), "Joint envelope")
        chain = robot._left_chain(joints)
        require((chain[3][:, 1, 3] > .28).all() and (chain[-1][:, 0, 3] > .37).all(), "Elbow/wrist envelope")
        cameras = np.stack([v.T_base_gripper @ mount for v in commands])
        camera_poses[method] = cameras
        camera_board = (corners - cameras[:, None, :3, 3]) @ cameras[:, :3, :3]
        uvw = camera_board @ K.T
        uv = uvw[:, :, :2] / uvw[:, :, 2:]
        require(((uvw[:, :, 2] > .26) & (uvw[:, :, 2] < .9)).all() and
                ((uv > [80., 75.]) & (uv < [560., 405.])).all(), f"{method} candidate clearance")
    aimed = camera_poses["center"]
    positions = aimed[:, :3, 3]
    forward = center - positions
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    expected = np.stack((right, np.cross(forward, right), forward), axis=-1)
    rotation_error = np.max(np.abs(expected - aimed[:, :3, :3]))
    require(rotation_error <= 2e-6, "Optical-axis direction or horizon changed")
    control_distances = np.linalg.norm(positions - camera_poses["position_control"][:, :3, 3], axis=1)
    require(control_distances.max() <= 2e-6, "Optical center mismatch between paired arms")
    original_distances = np.linalg.norm(positions - camera_poses["joint"][:, :3, 3], axis=1)
    pairs = diagnostics["pairs"]
    require([p["view_id"] for p in pairs] == list(range(2000, 2048)), "Pool pair order")
    replacements = [not np.array_equal(arms["joint"][i].q, arms["position_control"][i].q)
                    for i in range(2000, 2048)]
    require([p["replaced"] for p in pairs] == replacements and diagnostics["replacement_count"] == sum(replacements),
            "Replacement bookkeeping differs from joint commands")
    np.testing.assert_allclose(original_distances, [p["original_to_aimed_m"] for p in pairs], atol=1e-10, rtol=0)
    paired = [np.stack([arms[method][i].T_base_gripper for i in range(2000, 2048)]) @ truth
              for method in ("center", "position_control")]
    true_separations = np.linalg.norm(paired[0][:, :3, 3] - paired[1][:, :3, 3], axis=1)
    return dict(replacement_count=sum(replacements), max_control_optical_center_distance_m=float(control_distances.max()),
                max_aimed_rotation_element_error=float(rotation_error), max_original_to_aimed_m=float(original_distances.max()),
                mean_control_true_optical_center_distance_mm=float(1000 * true_separations.mean()),
                max_control_true_optical_center_distance_mm=float(1000 * true_separations.max()))


def visibility(tcp, truth, board):
    uv, depth = project(tcp, truth, board, np.concatenate((OUTLINE, BOARD_CENTER)))
    require(np.isfinite(uv).all() and depth.min() > 0, "Invalid board projection")
    margin = np.minimum(uv[:4], np.asarray(IMAGE_SIZE) - 1 - uv[:4]).min()
    offset = np.linalg.norm(uv[4] - K[:2, 2])
    return float(margin), float(offset)


def replay(directory, seed, method, pool, ids, heldout, truth, board, robot):
    data = read(directory / method / "run.json")
    require(data["method"] == method and data["seed"] == seed and data["budget"] == 24, (seed, method))
    require(set(data["heldout_ids"]) == set(ids) and
            sorted(data["usable_holdout_ids"]) == sorted(o.view.id for o in heldout), "Holdout mismatch")
    rows = data["rows"]
    require([r["attempt"] for r in rows] == list(range(1, 25)) and len(set(r["frame"] for r in rows)) == 24,
            "Invalid acquisition order")
    observations, checks = [], {}
    X = Y = None
    max_fk = 0.
    for row in rows:
        attempt = row["attempt"]
        selected, decision = choose(pool.values(), observations, X, Y, K)
        require(selected == row["view_id"] and decision["selection_phase"] == row["decision"]["selection_phase"],
                f"Different policy decision at {seed}/{method}/{attempt}")
        obs, corners, measured, fk_error = load_observation(directory / "frames", row["frame"], pool.pop(selected), robot)
        max_fk = max(max_fk, fk_error)
        require(corners == row["corner_count"] and (obs is not None) == row["success"],
                f"Different detection at {seed}/{method}/{attempt}")
        margin, offset = visibility(measured, truth, board)
        np.testing.assert_allclose([margin, offset], [row["actual_margin_px"], row["board_center_offset_px"]],
                                   atol=1e-7, rtol=0)
        updated = False
        if obs is not None:
            observations.append(obs)
            if len(observations) >= 3:
                try:
                    X0, Y0 = fit(observations)
                    X, Y = refine(observations, X0, Y0, K)
                    updated = True
                except ValueError:
                    pass
        require(updated == row["fit_updated"], f"Different fit result at {seed}/{method}/{attempt}")
        if attempt in CHECKPOINTS:
            saved = data["checkpoints"][str(attempt)]
            require(len(observations) == saved["successes"], f"Checkpoint successful frame count at {attempt}")
            metrics = ((*pose_error(X, truth), reprojection_rmse(heldout, X, Y)) if X is not None
                       else (None, None, None))
            diffs = {}
            for key, computed, tolerance in zip(METRICS, metrics, TOLERANCE, strict=True):
                recorded = saved[key]
                require((computed is None) == (recorded is None), (method, attempt, key))
                diff = None if computed is None else abs(computed - recorded)
                require(diff is None or diff <= tolerance, (seed, method, attempt, key, diff))
                diffs[key] = diff
            for original, matrix_key in ((X, "T_gripper_camera"), (Y, "T_base_board")):
                require((original is None) == (saved[matrix_key] is None), matrix_key)
                if original is not None:
                    np.testing.assert_allclose(original, saved[matrix_key], atol=1e-6, rtol=0)
            checks[attempt] = dict(measured=dict(zip(METRICS, metrics)), absolute_difference=diffs,
                                   valid_training_frames=len(observations))
    return dict(seed=seed, method=method, decisions_reproduced=len(rows), usable_holdouts=len(heldout),
                max_measured_tcp_fk_error=max_fk, checkpoints=checks)


def verify(trial):
    protocol = read(trial / "protocol.json")
    require(protocol["seeds"] == list(SEEDS) and set(protocol["methods"]) == set(METHODS) and
            protocol["candidates"] == 48 and protocol["heldout_per_seed"] == 6 and
            protocol["budget"] == 24 and tuple(protocol["checkpoints"]) == CHECKPOINTS and
            not any(protocol[k] for k in ("quality", "annealing", "full_board_constraint")), "Pilot protocol mismatch")
    robot = RobotModel(robot_version=ROBOT_809)
    details, geometry = [], {}
    for seed in SEEDS:
        directory = trial / f"seed_{seed}"
        ids, heldout, holdout_q = verify_holdout(directory, seed, robot)
        matrices = read(directory / "truth.json")
        truth, board = (rigid_pose(matrices[key]) for key in ("T_gripper_camera", "T_base_board"))
        pools = read(directory / "pools.json")
        arms = {method: load_pool(pools[method], seed, method, robot, holdout_q) for method in METHODS}
        geometry[seed] = verify_geometry(arms, pools["diagnostics"], robot, truth)
        for method in METHODS:
            details.append(replay(directory, seed, method, arms[method], ids, heldout, truth, board, robot))
    return dict(all_matched=True, opencv=cv2.__version__, seeds=list(SEEDS), measured_trajectories=len(details),
                decisions_reproduced=sum(r["decisions_reproduced"] for r in details),
                checkpoints_recomputed=sum(len(r["checkpoints"]) for r in details),
                metric_tolerances=dict(zip(METRICS, TOLERANCE)), geometry_by_seed=geometry, runs=details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    result = verify(args.trial)
    output = args.trial / "verification.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(f"Verified {result['decisions_reproduced']} decisions and {result['checkpoints_recomputed']} checkpoints")
