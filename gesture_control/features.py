"""Stage 3 — feature extraction.

Raw landmark coordinates depend on where the hand is in frame and how close
it is to the camera. Everything here works in *normalized* space instead:
wrist at the origin, distances measured in units of hand size
(wrist -> middle-finger MCP). A fist then looks like a fist anywhere in
frame, at any distance.
"""

from dataclasses import dataclass

import numpy as np

from . import config, detector as lm


@dataclass
class HandFeatures:
    fingers_extended: list[bool]  # [thumb, index, middle, ring, pinky]
    pinch_distance: float         # thumb tip <-> index tip, hand-size units
    index_tip: tuple[int, int]    # pixel coords, for drawing
    pinch_point: tuple[int, int]  # pixel midpoint of thumb/index tips
    palm_center: tuple[int, int]  # pixel center of the palm
    palm_direction: tuple[float, float]  # unit vector wrist -> fingers
    hand_scale: float             # wrist->middle-MCP in pixels; proxy for
                                  # how close the hand is to the camera

    @property
    def extended_count(self) -> int:
        return sum(self.fingers_extended)

    def above_palm(self, distance: float) -> tuple[int, int]:
        """A point `distance` hand-widths out from the palm, along the
        direction the fingers point — i.e. hovering above an open hand
        rather than sitting on top of it."""
        dx, dy = self.palm_direction
        off = distance * self.hand_scale
        return (int(self.palm_center[0] + dx * off),
                int(self.palm_center[1] + dy * off))


def _normalize(landmarks: np.ndarray) -> np.ndarray:
    """Translate wrist to origin, scale by wrist->middle-MCP distance."""
    origin = landmarks[lm.WRIST]
    scale = np.linalg.norm(landmarks[lm.MIDDLE_MCP] - origin)
    if scale < 1e-6:
        scale = 1e-6
    return (landmarks - origin) / scale


def extract(landmarks: np.ndarray, frame_shape) -> HandFeatures:
    """Compute scale/position-invariant features from one hand's landmarks."""
    n = _normalize(landmarks)
    wrist = n[lm.WRIST]

    def dist_from_wrist(i):
        return np.linalg.norm(n[i] - wrist)

    # A finger is extended when its tip is clearly farther from the wrist
    # than its PIP joint; a curled finger folds its tip back toward the palm.
    fingers = []
    thumb_dist = np.linalg.norm(n[lm.THUMB_TIP] - n[lm.INDEX_MCP])
    fingers.append(thumb_dist > config.THUMB_EXTENDED_DIST)
    for tip, pip in [
        (lm.INDEX_TIP, lm.INDEX_PIP),
        (lm.MIDDLE_TIP, lm.MIDDLE_PIP),
        (lm.RING_TIP, lm.RING_PIP),
        (lm.PINKY_TIP, lm.PINKY_PIP),
    ]:
        fingers.append(dist_from_wrist(tip) > config.EXTENDED_RATIO * dist_from_wrist(pip))

    pinch = float(np.linalg.norm(n[lm.THUMB_TIP] - n[lm.INDEX_TIP]))

    h, w = frame_shape[:2]
    ix, iy = landmarks[lm.INDEX_TIP][:2]
    tx, ty = landmarks[lm.THUMB_TIP][:2]

    # Palm center: mean of wrist and the four finger MCP knuckles — a stable
    # anchor that doesn't wobble when fingers move.
    palm_pts = landmarks[[lm.WRIST, lm.INDEX_MCP, lm.MIDDLE_MCP,
                          lm.RING_MCP, lm.PINKY_MCP]][:, :2]
    px, py = palm_pts.mean(axis=0)
    # Wrist -> middle knuckle, in pixels: both the hand's size and the
    # direction the fingers point.
    axis = (landmarks[lm.MIDDLE_MCP][:2] - landmarks[lm.WRIST][:2]) * [w, h]
    scale_px = float(np.linalg.norm(axis))
    direction = tuple(axis / scale_px) if scale_px > 1e-6 else (0.0, -1.0)

    return HandFeatures(
        fingers_extended=fingers,
        pinch_distance=pinch,
        index_tip=(int(ix * w), int(iy * h)),
        pinch_point=(int((ix + tx) / 2 * w), int((iy + ty) / 2 * h)),
        palm_center=(int(px * w), int(py * h)),
        palm_direction=(float(direction[0]), float(direction[1])),
        hand_scale=scale_px,
    )
