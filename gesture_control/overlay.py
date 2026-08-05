"""Stage 6b — HUD overlay: skeleton, gesture label, stability meter, status."""

import cv2
import numpy as np

from . import detector as lm
from .classifier import Gesture

_WHITE = (255, 255, 255)
_GRAY = (90, 90, 90)
_RED = (60, 60, 230)


def draw_skeleton(frame, landmarks: np.ndarray):
    h, w = frame.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _ in landmarks]
    for a, b in lm.CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], _GRAY, 2)
    for p in pts:
        cv2.circle(frame, p, 4, _WHITE, -1)


def draw_hud(frame, raw: Gesture, stable: Gesture, vote_fraction: float,
             brush_color, paused: bool, last_action: str, fps: float):
    h, w = frame.shape[:2]

    # Top-left panel: gesture + stability meter.
    cv2.rectangle(frame, (10, 10), (330, 96), (30, 30, 30), -1)
    cv2.putText(frame, f"gesture: {stable.value}", (22, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, _WHITE, 2)
    cv2.rectangle(frame, (22, 58), (222, 74), _GRAY, 1)
    cv2.rectangle(frame, (22, 58), (22 + int(200 * vote_fraction), 74),
                  _WHITE, -1)
    cv2.putText(frame, f"raw: {raw.value}", (232, 72),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, _GRAY, 1)
    cv2.putText(frame, f"{fps:4.1f} fps", (22, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, _GRAY, 1)

    # Brush color swatch.
    cv2.rectangle(frame, (w - 60, 10), (w - 10, 60), brush_color, -1)
    cv2.rectangle(frame, (w - 60, 10), (w - 10, 60), _WHITE, 2)

    if paused:
        cv2.putText(frame, "PAUSED  (fist to resume)", (w // 2 - 200, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, _RED, 3)
    if last_action:
        cv2.putText(frame, last_action, (22, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, _WHITE, 2)

    # Cheat sheet.
    guide = ("point=draw  pinch=stamp  palm=RASENGAN  2h-pinch=box  "
             "2h-point=lightning  peace=color  fist=pause  rock=clear  q=quit")
    cv2.putText(frame, guide, (w // 2 - 450, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, _GRAY, 1)
