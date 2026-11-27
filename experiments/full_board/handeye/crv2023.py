"""Geometric RGB-D initialization and an observation-space pool for Tianji.

The study's CRV 2023 variant uses CVG25's known base-frame reference point.
The frozen catalogue maps desired board-centre pixels and corrected axial
depths to fixed-orientation TCP commands using the first usable hand-eye fit.
"""
from itertools import product

import numpy as np

from .cvg25_views import TCP_ORIENTATION, _solve_grid_pose
from .crv_board_visibility import (BOARD_GRID_FIRST_ID, BOARD_MARGIN_PX, board_pixel_bounds, bootstrap_clearances,
                                   predicted_board_margin)
from .policies import Candidate
from .vision import IMAGE_SIZE, SQUARE_M


OBSERVATION_FIRST_ID = 3000
PIXEL_GRID = (7, 5)
DEPTH_RATIOS = (0.8, 1.0, 1.2)
# Designed working range in metres. These limits are also used for the
# workstation camera's nominal view sampling in RobotModel.candidates.
DEPTH_RANGE_M = (0.26, 0.9)


def select_bootstrap_view(candidates, observations, base_reference, *, full_board=False, K=None, anchors=()):
    """Use unattempted grid commands and measured poses of accepted frames."""
    views = sorted(candidates, key=lambda v: v.id)
    if not views:
        raise ValueError("No unattempted geometric initialization commands")
    if full_board:
        if K is None:
            raise ValueError("Whole-board initialization requires the camera intrinsics")
        has_anchor = bool(observations or anchors)
        if has_anchor:
            safe = bootstrap_clearances(views, [*observations, *anchors], K)
            views = [v for v in views if v.id in safe]
            if not views:
                raise ValueError("No unattempted initialization command fits the observed board's frustum clearance")
        elif views[0].id != 1000:
            raise ValueError("The starting command produced no valid RGB-D reference to bound bootstrap motion")

    def tool_point(pose):
        return pose[:3, :3].T @ (base_reference - pose[:3, 3])

    history = np.array([tool_point(obs.view.T_base_gripper) for obs in observations])
    points = np.array([tool_point(v.T_base_gripper) for v in views])
    if len(history) == 0:
        criterion = "first_available_grid_id"
        distances = np.zeros(len(views))
    elif len(history) == 1:
        criterion = "baseline_from_first_observation_m"
        distances = np.linalg.norm(points - history[0], axis=1)
    else:
        # The first principal axis is the line through two observations.
        # It also handles multiple collinear measurements after a failed fit.
        origin = history.mean(axis=0)
        _, _, axes = np.linalg.svd(history - origin, full_matrices=False)
        relative = points - origin
        distances = np.linalg.norm(relative - np.outer(relative @ axes[0], axes[0]), axis=1)
        criterion = "distance_from_history_principal_line_m"
    # Nominal ties should not depend on submicrometre IK residuals.
    selected = int(np.flatnonzero(distances >= np.max(distances) - 1e-6)[0])
    decision = dict(selection_phase="geometric_bootstrap", predicted_gain=None,
                    bootstrap_criterion=criterion, successful_history_size=len(history),
                    candidate_scores=[dict(view_id=int(view.id), predicted_gain=None,
                                           geometry_score_m=float(distance))
                                      for view, distance in zip(views, distances)])
    if full_board:
        decision["board_bootstrap"] = (dict(rule="prevalidated_first_command", view_id=1000)
                                       if not has_anchor else dict(rule="measured_frustum_clearance",
                                       eligible_count=len(views), **safe[views[selected].id]))
    return views[selected].id, decision


def generate_observation_views(robot, X, scale, base_reference, K, observations, attempted_views, *,
                               full_board=False, board_pose=None):
    """Build once after initialization and return commands plus their audit log.

    For B = known reference in base and c = corrected target in camera,
    t_base_tcp = B - R_base_tcp (R_tcp_camera c + t_tcp_camera).
    All distances and transforms below refer to the commanded TCP frame.
    """
    if len(observations) < 3 or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Generating CRV 2023 views requires an initialized RGB-D fit")
    corrected_depth = float(observations[0].reference_depth_m * scale)
    if not np.isfinite(corrected_depth) or corrected_depth <= 0:
        raise ValueError("Invalid corrected depth in the first successful observation")
    layers = np.unique(np.clip(corrected_depth * np.array(DEPTH_RATIOS), *DEPTH_RANGE_M))
    width, height = IMAGE_SIZE
    count_u, count_v = PIXEL_GRID
    views = []
    rows = []
    if full_board and board_pose is None:
        raise ValueError("Whole-board sampling requires an orientation estimated from acquired frames")
    first_id = BOARD_GRID_FIRST_ID if full_board else OBSERVATION_FIRST_ID
    used_positions = [v.T_base_gripper[:3, 3] for v in attempted_views]
    for layer, depth in enumerate(layers):
        # Leave image space for the tags around corner 17 at this depth.
        # This planning margin does not use the actual unobserved image.
        margin_u, margin_v = np.ceil(2 * SQUARE_M * np.diag(K)[:2] / depth + 8)
        low = np.array([margin_u, margin_v])
        high = np.array([width, height]) - 1 - low
        if full_board:
            rotation = X[:3, :3].T @ TCP_ORIENTATION.T @ board_pose[:3, :3]
            board_low, board_high = board_pixel_bounds(depth, rotation, K)
            # Integral pixel limits leave room for sub-pixel IK/FK tolerances.
            low = np.maximum(low, np.ceil(board_low))
            high = np.minimum(high, np.floor(board_high))
            if np.any(low > high):
                continue
        pixels_u = np.linspace(low[0], high[0], count_u)
        pixels_v = np.linspace(low[1], high[1], count_v)
        for index, (u, v) in enumerate(product(pixels_u, pixels_v)):
            view_id = first_id + layer * count_u * count_v + index
            camera_point = depth * np.linalg.solve(K, [u, v, 1.0])
            tcp_point = X[:3, :3] @ camera_point + X[:3, 3]
            target = base_reference - TCP_ORIENTATION @ tcp_point
            row = dict(id=view_id, target_pixel=[float(u), float(v)], target_depth_m=float(depth),
                       target_tcp_xyz_m=target.tolist())
            rows.append(row)
            if used_positions and np.min(np.linalg.norm(np.array(used_positions) - target, axis=1)) < 1e-4:
                row["status"] = "duplicate_position"
                continue
            try:
                q, pose = _solve_grid_pose(robot, target)
            except ValueError:
                row["status"] = "ik_unreachable"
                continue
            command = Candidate(view_id, q, pose)
            if full_board:
                margin = predicted_board_margin(command, X, base_reference, board_pose[:3, :3], K)
                row["board_margin_px"] = margin
                if margin is None or margin < BOARD_MARGIN_PX:
                    row["status"] = "board_margin"
                    continue
            views.append(command)
            used_positions.append(pose[:3, 3])
            row.update(status="accepted", q=q.tolist(), T_base_gripper=pose.tolist())
    plan = dict(policy="frozen_observation_space", first_observation_id=int(observations[0].view.id),
                bootstrap_attempt_ids=[int(view.id) for view in attempted_views],
                bootstrap_valid_ids=[int(obs.view.id) for obs in observations],
                freeze_T_tcp_camera=X.tolist(), freeze_depth_scale=float(scale),
                pixel_grid_xy=list(PIXEL_GRID), depth_ratios=list(DEPTH_RATIOS),
                depth_range_m=list(DEPTH_RANGE_M), depth_layers_m=layers.tolist(),
                projected_margin_squares=2, extra_margin_px=8,
                candidate_count=len(views), targets=rows)
    if full_board:
        plan.update(board_visibility="resample each depth layer within the four-corner inset",
                    board_margin_px=BOARD_MARGIN_PX, freeze_R_base_board=board_pose[:3, :3].tolist())
    return views, plan
