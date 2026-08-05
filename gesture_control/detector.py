"""Stage 2 — MediaPipe Hands wrapper.

Outputs 21 landmarks per detected hand as an (21, 3) numpy array in
MediaPipe's normalized image coordinates (x, y in [0, 1], z relative depth).
"""

import contextlib
import os
import sys

import cv2
import mediapipe as mp
import numpy as np

from . import config


@contextlib.contextmanager
def _muted_stderr():
    """OS-level stderr mute — MediaPipe's C++ logging bypasses Python."""
    try:
        fd = sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):
        yield
        return
    saved = os.dup(fd)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, fd)
        yield
    finally:
        os.dup2(saved, fd)
        os.close(saved)
        os.close(devnull)


class HandDetector:
    def __init__(self):
        # Construction and first inference print harmless native warnings
        # (XNNPACK delegate info, inference_feedback_manager) that look like
        # errors in the console — swallow them during warm-up only.
        with _muted_stderr():
            self._hands = mp.solutions.hands.Hands(
                max_num_hands=config.MAX_NUM_HANDS,
                min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
                min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
            )
            self._hands.process(np.zeros((64, 64, 3), dtype=np.uint8))

    def detect(self, frame_bgr) -> list[np.ndarray]:
        """Return a list of (21, 3) landmark arrays, one per hand."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._hands.process(rgb)
        if not result.multi_hand_landmarks:
            return []
        return [
            np.array([[lm.x, lm.y, lm.z] for lm in hand.landmark])
            for hand in result.multi_hand_landmarks
        ]

    def close(self):
        self._hands.close()


# Landmark indices (MediaPipe convention) used elsewhere.
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_TIP = 20

# Bone connections for skeleton drawing.
CONNECTIONS = list(mp.solutions.hands.HAND_CONNECTIONS)
