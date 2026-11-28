"""Repeatable exposure and printed-target defects applied to clean Isaac RGB frames."""
from functools import lru_cache

import numpy as np

from handeye.vision import BOARD_SIZE_M, IMAGE_SIZE, K, cv2


CONDITIONS = ("clean", "defocus", "motion", "print_fade", "print_warp", "combined")
SEVERE = "combined_severe"  # supplemental image-only breakdown check
WIDTH, HEIGHT = IMAGE_SIZE
BOARD_W, BOARD_H = BOARD_SIZE_M
PIXEL_X, PIXEL_Y = np.meshgrid(np.arange(WIDTH, dtype=np.float32), np.arange(HEIGHT, dtype=np.float32))


@lru_cache(maxsize=32)
def _fixture(seed):
    """One defect field in physical board coordinates and one optical setup per seed."""
    rng = np.random.default_rng([int(seed), 51921])
    m, n = 400, 300
    u, v = np.meshgrid(np.linspace(0, 1, m+1), np.linspace(0, 1, n+1))
    cx, cy = rng.uniform(.32, .68, 2)
    phi, psi = rng.uniform(0, 2*np.pi, 2)
    patch = np.exp(-.5 * (((u-cx)/.26)**2 + ((v-cy)/.22)**2))
    # A smoothly faded patch and narrow bands of missing toner within that patch.
    stripe = np.cos(2*np.pi * (6*u + 1.3*v) + phi)
    ink_loss = np.minimum(.98, .76*patch + .42*patch*np.clip((stripe-.86)/.12, 0., 1.))
    taper = np.sin(np.pi*u) * np.sin(np.pi*v)
    dx = .00075 * taper * np.sin(2*np.pi*v + phi)
    dy = .00055 * taper * np.cos(2*np.pi*u + psi)
    field = np.dstack((ink_loss, dx, dy)).astype(np.float32)
    theta = rng.uniform(0, 2*np.pi)
    ramp = np.clip(.5 + ((PIXEL_X/(WIDTH-1)-.5) * np.cos(theta)
                         + (PIXEL_Y/(HEIGHT-1)-.5) * np.sin(theta))*1.6, 0., 1.)
    motion_angle = rng.uniform(0, np.pi)
    axis = np.array([np.cos(motion_angle), np.sin(motion_angle)])
    kernels = []
    for length in (7., 3.):
        line = np.zeros((99, 99), dtype=np.uint8)
        a, b = (np.rint(49 + s*axis*(9*length/2)).astype(int) for s in (-1, 1))
        cv2.line(line, a, b, color=255, thickness=9, lineType=cv2.LINE_AA)
        kernel = cv2.resize(line.astype(np.float32), (11, 11), interpolation=cv2.INTER_AREA)
        kernels.append(kernel/kernel.sum())
    return field, ramp.astype(np.float32), kernels


def _printed(image, camera_board, field, fade, warp):
    """Map a single nominal sheet to the image and change only its projected pixels."""
    homography = K @ camera_board[:3, [0, 1, 3]]
    carton = np.float32([[[0, 0], [BOARD_W, 0], [BOARD_W, BOARD_H], [0, BOARD_H]]])
    projected = cv2.perspectiveTransform(carton, homography)[0]
    left, top = np.maximum(np.floor(projected.min(axis=0)).astype(int)-1, 0)
    right, bottom = np.minimum(np.ceil(projected.max(axis=0)).astype(int)+2, IMAGE_SIZE)
    if right <= left or bottom <= top:
        return image
    ys, xs = slice(top, bottom), slice(left, right)
    coord = np.dstack((PIXEL_X[ys, xs], PIXEL_Y[ys, xs]))
    physical = cv2.perspectiveTransform(coord, np.linalg.inv(homography))
    m, n = field.shape[1]-1, field.shape[0]-1
    atlas = physical * np.float32([m/BOARD_W, n/BOARD_H])
    local = cv2.remap(field, atlas, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    inside = ((physical >= 0.).all(axis=-1) &
              (physical <= np.float32([BOARD_W, BOARD_H])).all(axis=-1))
    if not inside.any():
        return image
    src = image[ys, xs]
    if warp:
        # Inverse map from the distorted surface coordinates to the nominal printed pattern.
        sample = cv2.perspectiveTransform(physical + local[:, :, 1:], homography)
        deformed = cv2.remap(image, sample, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        src = np.where(inside[:, :, None], deformed, src)
    if fade:
        # The paper colour follows the illuminated white squares in this exposure.
        paper = np.percentile(src[inside][::9], 92, axis=0).astype(np.float32)
        alpha = (inside * local[:, :, 0])[:, :, None]
        src = np.rint(src + alpha*np.maximum(0., paper-src)).clip(0, 255).astype(np.uint8)
    out = image.copy()
    out[ys, xs] = src
    return out


def degrade(rgb, camera_board, condition, seed):
    """Return the paired sensor image. The pose is used only to project print defects."""
    image = np.ascontiguousarray(rgb)
    if image.shape != (HEIGHT, WIDTH, 3) or image.dtype != np.uint8:
        raise ValueError("Expected a 640 by 480 uint8 RGB exposure")
    if condition not in (*CONDITIONS, SEVERE):
        raise ValueError(f"Unknown image stress condition {condition}")
    if condition == "clean":
        return image
    field, ramp, kernels = _fixture(int(seed))
    if condition in ("print_fade", "print_warp", "combined", SEVERE):
        image = _printed(image, np.asarray(camera_board, dtype=float), field,
                         condition != "print_warp", condition != "print_fade")
    if condition in ("defocus", "combined", SEVERE):
        sigma_low, sigma_high = (.40, 1.40) if condition == "combined" else (.65, 2.8)
        mild = cv2.GaussianBlur(image, (0, 0), sigma_low)
        strong = cv2.GaussianBlur(image, (0, 0), sigma_high)
        image = cv2.blendLinear(mild, strong, 1.-ramp, ramp)
    if condition in ("motion", "combined", SEVERE):
        image = cv2.filter2D(image, -1, kernels[1 if condition == "combined" else 0])
    return image
