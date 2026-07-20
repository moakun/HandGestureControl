"""Stage 6a — actions.

Owns the drawing canvas and app state, and maps gestures to effects:
POINT draws continuously, PINCH stamps a dot, PEACE cycles color,
FIST toggles pause, OPEN_PALM clears.
"""

import cv2
import numpy as np

from . import config
from .classifier import Gesture
from .features import HandFeatures


class ActionSystem:
    def __init__(self, frame_shape):
        h, w = frame_shape[:2]
        self.canvas = np.zeros((h, w, 3), dtype=np.uint8)
        self.color_index = 0
        self.paused = False
        self._prev_point: tuple[int, int] | None = None
        self.last_action = ""

    @property
    def color(self):
        return config.BRUSH_COLORS[self.color_index]

    def apply(self, stable: Gesture, event: Gesture | None, feats: HandFeatures | None):
        # One-shot events. While paused, only FIST (unpause) gets through.
        if event is Gesture.FIST:
            self.paused = not self.paused
            self.last_action = "paused" if self.paused else "resumed"
        elif event and not self.paused:
            if event is Gesture.OPEN_PALM:
                self.canvas[:] = 0
                self.last_action = "canvas cleared"
            elif event is Gesture.PEACE:
                self.color_index = (self.color_index + 1) % len(config.BRUSH_COLORS)
                self.last_action = "color changed"
            elif event is Gesture.PINCH and feats:
                cv2.circle(self.canvas, feats.pinch_point, config.STAMP_RADIUS,
                           self.color, -1)
                self.last_action = "dot stamped"

        # Continuous drawing while POINT is held.
        if stable is Gesture.POINT and feats and not self.paused:
            if self._prev_point is not None:
                cv2.line(self.canvas, self._prev_point, feats.index_tip,
                         self.color, config.BRUSH_THICKNESS)
            self._prev_point = feats.index_tip
        else:
            self._prev_point = None  # lift the pen so strokes don't connect

    def clear(self):
        self.canvas[:] = 0

    def composite(self, frame):
        """Blend the canvas onto the frame (black canvas pixels stay video)."""
        mask = self.canvas.any(axis=2)
        frame[mask] = cv2.addWeighted(frame, 0.25, self.canvas, 0.75, 0)[mask]
        return frame
