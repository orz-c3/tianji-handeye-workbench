"""Run selected methods online and record their requested RGB or RGB-D exposures."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from .experiment import (BOARD_POSE_VARIANTS, CameraSource, DEPTH_PLANE_METHOD, METHODS, ONLINE_METHOD, RGBD_METHODS,
                         run, save_image, write_json)
from .dvqf import DVQF_FIRST_ID
from .isaac_scene import IsaacCamera, save_validation_depths
from .kinematics import BASE_LINK, TCP_LINK
from .quality_history import read_history
from .robot_versions import add_robot_argument
from .vision import cv2


class RoundCamera:
    """Share measurements by commanded joint position. Each solver has its own Episode."""
    capture_backend = "isaac-live"
    depth_type = "distance_to_image_plane"
    depth_unit = "m"
    rgb_depth_registered = True
    depth_synchronized = True
    def __init__(self, sensor, directory, seed, methods, budget, validation_budget=6, validation_depth_frames=5):
        if validation_depth_frames < 1:
            raise ValueError("Each validation view requires at least one depth frame")
        directory.mkdir(parents=True, exist_ok=False)
        self.sensor = sensor
        self.model = sensor.model
        self.directory = directory
        self.seed = seed
        self.started = datetime.now(timezone.utc).isoformat()
        self._truth = sensor.truth()
        self.last_depth = None
        self.last_validation_depths = ()
        self.last_validation_depth_metadata = ()
        self.validation_depth_frames = validation_depth_frames
        self.capture_order = []
        self.rows = {}
        self.methods = methods
        self.budget = budget
        self.reference_point_base = None
        layouts = dict.fromkeys("board_variant" if method in BOARD_POSE_VARIANTS else
                                "grid" if method in RGBD_METHODS or method == "dvqf" else "arm"
                                for method in methods)
        for role in layouts:
            needs_fixture = role == "grid" and any(m in RGBD_METHODS for m in methods)
            layout = CameraSource("pinhole", directory, seed, grid=role == "grid",
                                  board_variant=role == "board_variant", comparison=True, depth=needs_fixture,
                                  robot_version=self.model, validation_budget=validation_budget)
            self.holdouts = layout.fixed_test_ids
            if needs_fixture:
                self.reference_point_base = layout.base_reference
            for view in (*layout.views, *layout.grid_views):
                if view.id in self.rows:
                    continue
                self.rows[view.id] = dict(id=view.id, role="holdout" if view.id in self.holdouts else role,
                                          q=view.q.tolist(),
                                          T_base_gripper=view.T_base_gripper.tolist())
        self.ids_by_q = {tuple(row["q"]): i for i, row in self.rows.items()}
        if len(self.ids_by_q) != len(self.rows):
            raise ValueError("Duplicate joint configurations in the acquisition pool")
        self.captured_by_q = {}

    def truth(self):
        return self._truth

    def _check_view(self, view):
        row = self.rows[view.id]
        if not (np.allclose(view.q, row["q"], rtol=0, atol=1e-10)
                and np.allclose(view.T_base_gripper, row["T_base_gripper"], rtol=0, atol=1e-9)):
            raise ValueError(f"Command for view {view.id} differs from its registered pose")

    def register_annealed_view(self, view, method):
        if method not in self.methods or self.ids_by_q.get(tuple(view.q)) in self.holdouts:
            raise ValueError(f"Invalid annealed command for {method}: {view.id}")
        if view.id in self.rows:
            self._check_view(view)
            return
        self.rows[view.id] = dict(id=view.id, role="annealed", method=method,
                                  q=view.q.tolist(), T_base_gripper=view.T_base_gripper.tolist())
        self.ids_by_q.setdefault(tuple(view.q), view.id)

    def acquire_view(self, view):
        if DVQF_FIRST_ID <= view.id < DVQF_FIRST_ID + self.budget and "dvqf" in self.methods and view.id not in self.rows:
            if self.ids_by_q.get(tuple(view.q)) in self.holdouts:
                raise ValueError(f"DVQF command {view.id} duplicates a held-out command")
            self.rows[view.id] = dict(id=view.id, role="dvqf", q=view.q.tolist(),
                                      T_base_gripper=view.T_base_gripper.tolist())
            self.ids_by_q.setdefault(tuple(view.q), view.id)
        self._check_view(view)
        return self._acquire(view.id)

    def acquire_depth_view(self, view, count):
        """Capture one stationary training or holdout burst for the depth-plane solver."""
        self._check_view(view)
        if count != self.validation_depth_frames or count < 1:
            raise ValueError("Depth burst size differs from the paired acquisition configuration")
        return self._acquire(view.id, burst=count)

    def acquire(self, q):
        return self._acquire(self.ids_by_q[tuple(q)])

    def _acquire(self, view_id, burst=0):
        row = self.rows[view_id]
        key = tuple(row["q"])
        self.last_depth = None
        self.last_validation_depths = ()
        self.last_validation_depth_metadata = ()
        validation = view_id in self.holdouts
        if key in self.captured_by_q and "image" not in row:
            original = self.rows[self.captured_by_q[key]]
            if validation or original["id"] in self.holdouts:
                raise ValueError(f"Validation pose {view_id} overlaps another commanded view")
            row.update({field: original[field] for field in ("image", "T_measured", "depth", "depth_frames",
                                                              "depth_frame_metadata") if field in original})
        if "image" in row:
            raw = np.fromfile(self.directory / row["image"], dtype=np.uint8)
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if bgr is None:
                raise OSError(f"Cannot decode stored frame at view {view_id}")
            if burst:
                if len(row.get("depth_frames", ())) != burst:
                    raise ValueError(f"Cached view {view_id} lacks its requested stationary depth burst")
                self.last_validation_depths = tuple(np.load(self.directory / path, allow_pickle=False)
                                                    for path in row["depth_frames"])
                self.last_validation_depth_metadata = tuple(row["depth_frame_metadata"])
                self.last_depth = self.last_validation_depths[0]
            elif row["role"] in ("grid", "dvqf") and "depth" in row:
                self.last_depth = np.load(self.directory / row["depth"], allow_pickle=False)
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), np.asarray(row["T_measured"])
        if burst:
            rgb, measured = self.sensor.acquire_validation_depth(np.asarray(row["q"]), burst)
            self.last_validation_depths = self.sensor.last_validation_depths
            self.last_validation_depth_metadata = self.sensor.last_validation_depth_metadata
        else:
            rgb, measured = self.sensor.acquire(np.asarray(row["q"]), with_depth=row["role"] in ("grid", "dvqf"))
        self.last_depth = self.sensor.last_depth
        image = f"view_{view_id:03d}.png"
        depth = f"depth_{view_id:03d}.npy"
        save_image(self.directory / image, rgb)
        if burst:
            row.update(depth=depth, **save_validation_depths(self.directory, depth, self.sensor, burst))
        elif self.last_depth is not None:
            np.save(self.directory / depth, self.last_depth, allow_pickle=False)
            row["depth"] = depth
        row.update(image=image, T_measured=measured.tolist())
        self.capture_order.append(view_id)
        self.captured_by_q[key] = view_id
        print(f"LIVE_FRAME {self.seed} {view_id}", flush=True)
        return rgb, measured

    def finish(self, folders):
        expected = set(self.holdouts)
        selected_by_method = {}
        board_model_hashes = set()
        online_rule = None
        history_record = None
        for folder in folders:
            actions = json.loads((folder / "actions.json").read_text(encoding="utf-8"))
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            selected_by_method[summary["method"]] = [a["id"] for a in actions]
            if summary.get("board_quality_model_sha256"):
                board_model_hashes.add(summary["board_quality_model_sha256"])
            if "online_quality_rule" in summary:
                online_rule = summary["online_quality_rule"]
                history_record = summary.get("online_quality_history")
                if history_record is not None:
                    filename = history_record["file"]
                    copyfile(folder / filename, self.directory / filename)
            ids = {a["id"] for a in actions}
            if len(ids) != len(actions) or len(ids) != self.budget or ids.intersection(self.holdouts):
                raise ValueError(f"Unexpected acquisition sequence in {folder}")
            expected.update(ids)
        recorded = {i for i, row in self.rows.items() if "image" in row}
        expected_commands = {tuple(self.rows[i]["q"]) for i in expected}
        if recorded != expected or len(self.capture_order) != len(expected_commands):
            raise ValueError(f"Captured frames differ from selected and held-out views for seed {self.seed}")
        x, board = self.truth()
        write_json(self.directory / "truth.json", dict(T_gripper_camera=x.tolist(), T_base_board=board.tolist()))
        manifest = dict(source="isaac-rtx", acquisition="method_comparison", partial_bank=True,
                        methods=self.methods, budget=self.budget, validation_budget=len(self.holdouts),
                        seed=self.seed, **self.model.metadata(),
                        method_execution_order=list(selected_by_method), selected_by_method=selected_by_method,
                        base_frame=BASE_LINK, gripper_frame=TCP_LINK,
                        appearance=self.model.appearance_path.name,
                        appearance_urdf_sha256=self.model.appearance_sha256,
                        camera=str(self.sensor.camera.GetPath()), holdout_ids=self.holdouts,
                        started_utc=self.started, finished_utc=datetime.now(timezone.utc).isoformat(),
                        capture_order=self.capture_order, views=[self.rows[i] for i in sorted(self.rows)])
        if self.reference_point_base is not None:
            manifest["reference_point_base"] = self.reference_point_base.tolist()
        if any("depth" in row for row in self.rows.values()):
            manifest.update(depth_type=self.depth_type, depth_unit=self.depth_unit,
                            rgb_depth_registered=self.rgb_depth_registered, depth_synchronized=self.depth_synchronized)
        if DEPTH_PLANE_METHOD in self.methods:
            manifest.update(depth_frames_per_pose=self.validation_depth_frames,
                            validation_depth_frames=self.validation_depth_frames)
        if board_model_hashes:
            if len(board_model_hashes) != 1:
                raise ValueError("Board quality model changed during the comparison")
            manifest["board_quality_model_sha256"] = board_model_hashes.pop()
        if online_rule is not None:
            manifest["online_quality_rule"] = online_rule
        if history_record is not None:
            manifest["online_quality_history"] = history_record
        pending = self.directory / "manifest.pending"
        write_json(pending, manifest)
        pending.replace(self.directory / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_robot_argument(parser)
    parser.add_argument("--trial", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", required=True, type=int)
    parser.add_argument("--methods", choices=METHODS, nargs="+", required=True)
    parser.add_argument("--budget", required=True, type=int)
    parser.add_argument("--validation-budget", type=int, default=6)
    parser.add_argument("--validation-depth-frames", type=int, default=5)
    parser.add_argument("--quality-alarm", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use unique, non-negative seeds")
    if len(args.methods) > 4 or len(set(args.methods)) != len(args.methods) or not 1 <= args.budget <= 48:
        parser.error("Select one to four distinct methods and a budget between 1 and 48")
    if not 1 <= args.validation_budget <= 48:
        parser.error("Validation budget must be between 1 and 48")
    if args.validation_depth_frames < 1:
        parser.error("Each validation view requires at least one depth frame")
    trial = args.trial.resolve()
    config_path = trial / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8-sig")) if config_path.is_file() else {}
    rule = config.get("online_quality_rule")
    history = read_history(trial, config["online_quality_history"]) if "online_quality_history" in config else None
    if args.quality_alarm:
        from .quality_alarm_log import RunAlarms
    depth_methods = {DEPTH_PLANE_METHOD, *RGBD_METHODS, "dvqf"}
    # Capture the richest exposure first so later policies can reuse its RGB at coincident poses.
    capture_order = sorted(args.methods, key=lambda m: 0 if m == DEPTH_PLANE_METHOD else 1 if m in depth_methods else 2)
    with IsaacCamera(headless=True, depth=any(m in depth_methods for m in args.methods),
                     robot_version=args.robot_version) as sensor:
        for seed in args.seeds:
            directory = trial / "captures" / f"seed_{seed}"
            camera = RoundCamera(sensor, directory, seed, args.methods, args.budget, args.validation_budget,
                                 args.validation_depth_frames)
            folders = []
            alarms = RunAlarms() if args.quality_alarm else None
            for method in capture_order:
                print(f"LIVE_METHOD {seed} {method}", flush=True)
                options = argparse.Namespace(method=method, backend="isaac-live", budget=args.budget, seed=seed,
                                             robot_version=args.robot_version, validation_budget=args.validation_budget,
                                             validation_depth_frames=args.validation_depth_frames,
                                             comparison=True, dataset=None, scene_seed=seed,
                                             output=trial / "runs" / f"seed_{seed}", progress_json=False,
                                             online_quality_rule=rule)
                if method == ONLINE_METHOD and history is not None:
                    options.quality_library = config["quality_library"]
                    options.online_quality_input = history
                folders.append(alarms.run(options, camera) if alarms is not None else run(options, camera))
            camera.finish(folders)
            print(f"ROUND READY {seed} {directory / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
