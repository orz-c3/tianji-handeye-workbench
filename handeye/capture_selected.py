"""Run the selected methods online and save every distinct requested Isaac RGB-D frame."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .experiment import (BOARD_POSE_VARIANTS, CameraSource, CRV_METHODS, METHODS, RGBD_METHODS,
                         run, save_image, write_json)
from .dvqf import DVQF_FIRST_ID
from .isaac_scene import IsaacCamera
from .kinematics import BASE_LINK, MODEL_ID, TCP_LINK, URDF_SHA256
from .model_geometry import APPEARANCE_PATH
from .vision import cv2


class RoundCamera:
    """Share measurements by commanded joint position. Each solver has its own Episode."""
    def __init__(self, sensor, directory, seed, methods, budget):
        directory.mkdir(parents=True, exist_ok=False)
        self.sensor = sensor
        self.directory = directory
        self.seed = seed
        self.started = datetime.now(timezone.utc).isoformat()
        self._truth = sensor.truth()
        self.last_depth = None
        self.capture_order = []
        self.rows = {}
        self.methods = methods
        self.budget = budget
        layouts = dict.fromkeys("board_variant" if method in BOARD_POSE_VARIANTS else
                                "grid" if method in RGBD_METHODS or method == "dvqf" else "arm"
                                for method in methods)
        for role in layouts:
            layout = CameraSource("pinhole", directory, seed, grid=role == "grid",
                                  board_variant=role == "board_variant", comparison=True, depth=True)
            self.holdouts = layout.fixed_test_ids
            self.reference = layout.base_reference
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

    def register_observation_views(self, views):
        """Record the entire generated pool so offline scoring sees the same alternatives."""
        for view in views:
            if not 3000 <= view.id < 10000:
                raise ValueError(f"Observation candidate overlaps a reserved view ID: {view.id}")
            if self.ids_by_q.get(tuple(view.q)) in self.holdouts:
                raise ValueError(f"Observation candidate {view.id} duplicates a held-out command")
            if view.id in self.rows:
                self._check_view(view)
                continue
            self.rows[view.id] = dict(id=view.id, role="observation", q=view.q.tolist(),
                                      T_base_gripper=view.T_base_gripper.tolist())
            self.ids_by_q.setdefault(tuple(view.q), view.id)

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

    def acquire(self, q):
        return self._acquire(self.ids_by_q[tuple(q)])

    def _acquire(self, view_id):
        row = self.rows[view_id]
        key = tuple(row["q"])
        if key in self.captured_by_q and "image" not in row:
            original = self.rows[self.captured_by_q[key]]
            row.update({field: original[field] for field in ("image", "depth", "T_measured")})
        if "image" in row:
            raw = np.fromfile(self.directory / row["image"], dtype=np.uint8)
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if bgr is None:
                raise OSError(f"Cannot decode stored frame at view {view_id}")
            self.last_depth = np.load(self.directory / row["depth"], allow_pickle=False)
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), np.asarray(row["T_measured"])
        rgb, measured = self.sensor.acquire(np.asarray(row["q"]))
        self.last_depth = self.sensor.last_depth
        image = f"view_{view_id:03d}.png"
        depth = f"depth_{view_id:03d}.npy"
        save_image(self.directory / image, rgb)
        np.save(self.directory / depth, self.last_depth, allow_pickle=False)
        row.update(image=image, depth=depth, T_measured=measured.tolist())
        self.capture_order.append(view_id)
        self.captured_by_q[key] = view_id
        print(f"LIVE_FRAME {self.seed} {view_id}", flush=True)
        return rgb, measured

    def finish(self, folders):
        expected = set(self.holdouts)
        selected_by_method = {}
        board_model_hashes = set()
        for folder in folders:
            actions = json.loads((folder / "actions.json").read_text(encoding="utf-8"))
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            selected_by_method[summary["method"]] = [a["id"] for a in actions]
            if summary.get("board_quality_model_sha256"):
                board_model_hashes.add(summary["board_quality_model_sha256"])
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
                        methods=self.methods, budget=self.budget, seed=self.seed, model_id=MODEL_ID,
                        method_execution_order=list(selected_by_method), selected_by_method=selected_by_method,
                        urdf_sha256=URDF_SHA256, base_frame=BASE_LINK, gripper_frame=TCP_LINK,
                        appearance=APPEARANCE_PATH.name,
                        appearance_urdf_sha256=sha256(APPEARANCE_PATH.read_bytes()).hexdigest(),
                        camera=str(self.sensor.camera.GetPath()), depth_type="distance_to_image_plane",
                        depth_unit="m", reference_point_base=self.reference.tolist(), holdout_ids=self.holdouts,
                        started_utc=self.started, finished_utc=datetime.now(timezone.utc).isoformat(),
                        capture_order=self.capture_order, views=[self.rows[i] for i in sorted(self.rows)])
        if board_model_hashes:
            if len(board_model_hashes) != 1:
                raise ValueError("Board quality model changed during the comparison")
            manifest["board_quality_model_sha256"] = board_model_hashes.pop()
        pending = self.directory / "manifest.pending"
        write_json(pending, manifest)
        pending.replace(self.directory / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", required=True, type=int)
    parser.add_argument("--methods", choices=METHODS, nargs="+", required=True)
    parser.add_argument("--budget", required=True, type=int)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use unique, non-negative seeds")
    if len(args.methods) > 4 or len(set(args.methods)) != len(args.methods) or not 1 <= args.budget <= 48:
        parser.error("Select one to four distinct methods and a budget between 1 and 48")
    trial = args.trial.resolve()
    with IsaacCamera(headless=True, depth=True) as sensor:
        for round_index, seed in enumerate(args.seeds):
            directory = trial / "captures" / f"seed_{seed}"
            camera = RoundCamera(sensor, directory, seed, args.methods, args.budget)
            folders = []
            order = args.methods
            if set(order) == set(CRV_METHODS):
                offset = round_index % len(order)
                order = order[offset:] + order[:offset]
            for method in order:
                print(f"LIVE_METHOD {seed} {method}", flush=True)
                options = argparse.Namespace(method=method, backend="isaac-live", budget=args.budget, seed=seed,
                                             comparison=True, dataset=None, scene_seed=seed,
                                             output=trial / "runs" / f"seed_{seed}", progress_json=False)
                folders.append(run(options, camera))
            camera.finish(folders)
            print(f"ROUND READY {seed} {directory / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
