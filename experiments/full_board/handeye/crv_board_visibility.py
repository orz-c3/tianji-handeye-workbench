"""Pre-shot field-of-view checks for the four physical ChArUco board corners."""
import numpy as np

from .vision import BOARD_SIZE_M, IMAGE_SIZE


BOARD_MARGIN_PX = 8.0
BOARD_GRID_FIRST_ID = 4000
BOARD_CONTINUOUS_ID_BASE = {"crv2023_anneal": 70000, "crv2023_quality_anneal": 80000}
_HALF_WIDTH, _HALF_HEIGHT = np.asarray(BOARD_SIZE_M) / 2
_CORNERS_FROM_CENTRE = np.array([
    [-_HALF_WIDTH, -_HALF_HEIGHT, 0.], [_HALF_WIDTH, -_HALF_HEIGHT, 0.],
    [_HALF_WIDTH, _HALF_HEIGHT, 0.], [-_HALF_WIDTH, _HALF_HEIGHT, 0.],
])

def bootstrap_clearances(views, observations, K):
    """Bound motion before a hand-eye estimate exists for fixed-wrist translation.

    The camera-space translation length equals the commanded wrist displacement
    irrespective of the unknown mount rotation. Every translation shorter than
    the minimum point-to-plane clearance keeps all corners inside the frustum.
    """
    anchors = []
    board_corners = _CORNERS_FROM_CENTRE + [_HALF_WIDTH, _HALF_HEIGHT, 0.]
    high = np.asarray(IMAGE_SIZE) - 1 - BOARD_MARGIN_PX
    planes = np.array([K[0] - BOARD_MARGIN_PX * K[2], high[0] * K[2] - K[0],
                       K[1] - BOARD_MARGIN_PX * K[2], high[1] * K[2] - K[1], K[2]])
    planes /= np.linalg.norm(planes, axis=1)[:, None]
    for obs in observations:
        pose = obs.T_camera_board
        if pose is None:
            continue
        corners = board_corners @ pose[:3, :3].T + pose[:3, 3]
        radius = np.min(corners @ planes.T) - 0.001  # 1 mm reserve on the PnP-based estimate
        if radius > 0:
            anchors.append((obs.view, float(radius)))
    safe = {}
    for view in views:
        for anchor, radius in anchors:
            command = view.T_base_gripper
            previous = anchor.T_base_gripper
            if not np.allclose(previous[:3, :3], command[:3, :3], rtol=0, atol=2e-5):
                continue
            distance = float(np.linalg.norm(command[:3, 3] - previous[:3, 3]))
            if distance <= radius:
                safe[view.id] = dict(anchor_id=int(anchor.id), clearance_radius_m=radius, displacement_m=distance)
                break
    return safe


def board_pixel_bounds(depth, rotation_camera_board, K):
    """Admissible centre pixels for this depth and orientation under a pinhole K.

    A centred corner offset d adds K d to the centre's homogeneous image
    coordinates. Constrain every such projection between the inset borders.
    """
    offsets = _CORNERS_FROM_CENTRE @ rotation_camera_board.T
    depths = depth + offsets[:, 2]
    if depth <= 0 or np.any(depths <= 0):
        raise ValueError("Whole board requires positive depth at all four corners")
    shifts = offsets @ K[:2].T
    far_border = np.asarray(IMAGE_SIZE) - 1. - BOARD_MARGIN_PX
    low = np.max((BOARD_MARGIN_PX * depths[:, None] - shifts) / depth, axis=0)
    high = np.min((far_border * depths[:, None] - shifts) / depth, axis=0)
    return low, high


def predicted_board_margin(view, X, reference_base, rotation_base_board, K):
    """Project using the fixture centre and the currently estimated orientations."""
    camera = view.T_base_gripper @ X
    centre = camera[:3, :3].T @ (reference_base - camera[:3, 3])
    rotation = camera[:3, :3].T @ rotation_base_board
    corners = _CORNERS_FROM_CENTRE @ rotation.T + centre
    if np.any(corners[:, 2] <= 0):
        return None
    pixels = (corners @ K[:2].T) / corners[:, 2, None]
    return float(np.min(np.minimum(pixels, np.asarray(IMAGE_SIZE) - 1 - pixels)))
