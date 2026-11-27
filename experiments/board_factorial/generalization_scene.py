"""Physical fixture settings for paired generalization trials in the Isaac stage."""
from dataclasses import asdict, dataclass

import numpy as np

from handeye.isaac_scene import BOARD, OPTICAL_TO_USD, gf_matrix
from handeye.kinematics import T_BASE_BOARD, T_FLANGE_CAMERA, _transform
from handeye.vision import BOARD_SIZE_M


@dataclass(frozen=True)
class Fixture:
    board_center_shift_base_mm: tuple
    board_local_rpy_deg: tuple
    camera_shift_flange_mm: tuple
    camera_local_rpy_deg: tuple
    dome_intensity: float


_FIXTURES = {
    "baseline": Fixture((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), 900.),
    "board_shift": Fixture((8, -6, 5), (2, -1.5, 1), (0, 0, 0), (0, 0, 0), 900.),
    "remount_dim": Fixture((-6, 5, -4), (-1.5, 1, -2), (3, -2, 3), (-1.5, 1., -1.), 630.),
}
SCENARIOS = tuple(_FIXTURES)


def fixture_poses(scenario):
    """Absolute optical camera and board transforms from the original scene geometry."""
    setting = _FIXTURES[scenario]
    # The board rotates about its pattern centre. Position shifts use the base axes.
    center = np.array([*np.asarray(BOARD_SIZE_M) / 2., 0.])
    board = T_BASE_BOARD @ _transform(np.radians(setting.board_local_rpy_deg))
    board[:3, 3] += ((T_BASE_BOARD[:3, :3] - board[:3, :3]) @ center
                     + np.asarray(setting.board_center_shift_base_mm) / 1000.)
    camera = T_FLANGE_CAMERA @ _transform(np.radians(setting.camera_local_rpy_deg))
    camera[:3, 3] += np.asarray(setting.camera_shift_flange_mm) / 1000.
    return camera, board


def configure(sensor, scenario):
    """Set session-only transforms, verify stage truth, and return JSON-ready metadata."""
    from pxr import Usd

    camera, board = fixture_poses(scenario)
    setting = _FIXTURES[scenario]
    stage = sensor.stage
    sky = stage.GetPrimAtPath("/World/Sky").GetAttribute("inputs:intensity")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.GetPrimAtPath(BOARD).GetAttribute("xformOp:transform").Set(gf_matrix(board))
        sensor.camera.GetAttribute("xformOp:transform").Set(gf_matrix(camera @ OPTICAL_TO_USD))
        sky.Set(setting.dome_intensity)
    actual_camera, actual_board = sensor.truth()
    np.testing.assert_allclose(actual_camera, camera, atol=1e-9, rtol=0)
    np.testing.assert_allclose(actual_board, board, atol=1e-9, rtol=0)
    if sky.Get() != setting.dome_intensity:
        raise ValueError(f"Dome intensity was not applied for {scenario}")
    return dict(scenario=scenario, **asdict(setting),
                T_gripper_camera=actual_camera.round(12).tolist(),
                T_base_board=actual_board.round(12).tolist())
