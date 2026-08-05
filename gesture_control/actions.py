"""Stage 6a — actions.

Owns the drawing canvas and app state, and maps gestures to effects:
POINT draws continuously, PINCH stamps a dot, PEACE cycles color,
FIST toggles pause, ROCK clears. (OPEN_PALM is handled in main.py — a
held palm summons the Rasengan.)
"""

import cv2
import numpy as np

from . import config, magic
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
            if event is Gesture.ROCK:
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

    def composite(self, frame, glow=None):
        """Render the canvas as glowing neon light over the video."""
        if glow is not None:
            glow.add(self.canvas, 0.9)
        else:
            magic.add_glow(frame, self.canvas, sigma=6.0, strength=0.9)
        return frame
