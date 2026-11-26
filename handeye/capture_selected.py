"""Run the selected methods online and save every distinct requested Isaac RGB-D frame."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .experiment import CameraSource, GRID_METHODS, METHODS, run, save_image, write_json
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
        # Build exactly the command catalogue used by experiment.run. Only arm methods
        # need the variable-orientation candidate generator.
        for grid in dict.fromkeys(method in GRID_METHODS for method in methods):
            layout = CameraSource("pinhole", directory, seed, grid=grid, comparison=True, depth=True)
            self.holdouts = layout.fixed_test_ids
            self.reference = layout.base_reference
            for view in (*layout.views, *layout.grid_views):
                if view.id in self.rows:
                    continue
                role = "holdout" if view.id in self.holdouts else ("grid" if grid else "arm")
                self.rows[view.id] = dict(id=view.id, role=role, q=view.q.tolist(),
                                          T_base_gripper=view.T_base_gripper.tolist())
        self.ids_by_q = {tuple(row["q"]): i for i, row in self.rows.items()}
        if len(self.ids_by_q) != len(self.rows):
            raise ValueError("Duplicate joint configurations in the acquisition pool")

    def truth(self):
        return self._truth

    def acquire(self, q):
        view_id = self.ids_by_q[tuple(q)]
        row = self.rows[view_id]
        if "image" in row:
            raw = np.fromfile(self.directory / row["image"], dtype=np.uint8)
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if bgr is None:
                raise OSError(f"Cannot decode stored frame at view {view_id}")
            self.last_depth = np.load(self.directory / row["depth"], allow_pickle=False)
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), np.asarray(row["T_measured"])
        rgb, measured = self.sensor.acquire(q)
        self.last_depth = self.sensor.last_depth
        image = f"view_{view_id:03d}.png"
        depth = f"depth_{view_id:03d}.npy"
        save_image(self.directory / image, rgb)
        np.save(self.directory / depth, self.last_depth, allow_pickle=False)
        row.update(image=image, depth=depth, T_measured=measured.tolist())
        self.capture_order.append(view_id)
        print(f"LIVE_FRAME {self.seed} {view_id}", flush=True)
        return rgb, measured

    def finish(self, folders):
        expected = set(self.holdouts)
        for folder in folders:
            actions = json.loads((folder / "actions.json").read_text(encoding="utf-8"))
            ids = {a["id"] for a in actions}
            if len(ids) != len(actions) or len(ids) != self.budget or ids.intersection(self.holdouts):
                raise ValueError(f"Unexpected acquisition sequence in {folder}")
            expected.update(ids)
        if set(self.capture_order) != expected or len(self.capture_order) != len(expected):
            raise ValueError(f"Captured frames differ from selected and held-out views for seed {self.seed}")
        x, board = self.truth()
        write_json(self.directory / "truth.json", dict(T_gripper_camera=x.tolist(), T_base_board=board.tolist()))
        manifest = dict(source="isaac-rtx", acquisition="method_comparison", partial_bank=True,
                        methods=self.methods, budget=self.budget, seed=self.seed, model_id=MODEL_ID,
                        urdf_sha256=URDF_SHA256, base_frame=BASE_LINK, gripper_frame=TCP_LINK,
                        appearance=APPEARANCE_PATH.name,
                        appearance_urdf_sha256=sha256(APPEARANCE_PATH.read_bytes()).hexdigest(),
                        camera=str(self.sensor.camera.GetPath()), depth_type="distance_to_image_plane",
                        depth_unit="m", reference_point_base=self.reference.tolist(), holdout_ids=self.holdouts,
                        started_utc=self.started, finished_utc=datetime.now(timezone.utc).isoformat(),
                        capture_order=self.capture_order, views=[self.rows[i] for i in sorted(self.rows)])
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
    if len(args.methods) > 2 or len(set(args.methods)) != len(args.methods) or not 1 <= args.budget <= 48:
        parser.error("Select one or two distinct methods and a budget between 1 and 48")
    trial = args.trial.resolve()
    with IsaacCamera(headless=True, depth=True) as sensor:
        for seed in args.seeds:
            directory = trial / "captures" / f"seed_{seed}"
            camera = RoundCamera(sensor, directory, seed, args.methods, args.budget)
            folders = []
            for method in args.methods:
                print(f"LIVE_METHOD {seed} {method}", flush=True)
                options = argparse.Namespace(method=method, backend="isaac-live", budget=args.budget, seed=seed,
                                             comparison=True, dataset=None, scene_seed=seed,
                                             output=trial / "runs" / f"seed_{seed}", progress_json=False)
                folders.append(run(options, camera))
            camera.finish(folders)
            print(f"ROUND READY {seed} {directory / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
