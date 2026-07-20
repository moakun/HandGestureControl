"""Two-hand effect box.

Pinch with both hands to grab two corners of a rectangle; the box tracks
your pinch points live. Release either pinch and the box locks in place,
and the video content inside cycles through the effects in effects.py.

Small state machine (IDLE -> FRAMING -> LOCKED) with its own frame-count
debounce, since the two-hand gesture never goes through the single-hand
debouncer.
"""

import time
from enum import Enum, auto

import cv2

from . import config
from .effects import EFFECTS

_WHITE = (255, 255, 255)


class BoxState(Enum):
    IDLE = auto()
    FRAMING = auto()
    LOCKED = auto()


class BoxController:
    def __init__(self):
        self.state = BoxState.IDLE
        self._corners: tuple[tuple[int, int], tuple[int, int]] | None = None
        self._engage_count = 0
        self._release_count = 0
        self._locked_at = 0.0
        self._effect_offset = 0

    @property
    def capturing(self) -> bool:
        """True while the two-hand gesture owns the pinch — single-hand
        actions should be suppressed."""
        return self.state is BoxState.FRAMING or self._engage_count > 0

    def update(self, pinch_points: list[tuple[int, int]]):
        """Feed the pinch points of all currently-pinching hands (raw,
        per-frame). Two points means both hands are pinching."""
        both = len(pinch_points) >= 2

        if self.state is not BoxState.FRAMING:
            if both:
                self._engage_count += 1
                if self._engage_count >= config.BOX_ENGAGE_FRAMES:
                    self.state = BoxState.FRAMING
                    self._corners = (pinch_points[0], pinch_points[1])
                    self._release_count = 0
            else:
                self._engage_count = 0
            return

        # FRAMING: corners follow the hands; a sustained release locks.
        if both:
            self._corners = (pinch_points[0], pinch_points[1])
            self._release_count = 0
        else:
            self._release_count += 1
            if self._release_count >= config.BOX_RELEASE_FRAMES:
                self._engage_count = 0
                x0, y0, x1, y1 = self._rect()
                if x1 - x0 >= config.BOX_MIN_SIDE and y1 - y0 >= config.BOX_MIN_SIDE:
                    self.state = BoxState.LOCKED
                    self._locked_at = time.monotonic()
                    self._effect_offset += 1  # each new box starts on a fresh effect
                else:
                    self.clear()

    def clear(self):
        self.state = BoxState.IDLE
        self._corners = None
        self._engage_count = 0
        self._release_count = 0

    def _rect(self):
        (ax, ay), (bx, by) = self._corners
        return min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)

    def _current_effect(self):
        elapsed = time.monotonic() - self._locked_at
        idx = (self._effect_offset + int(elapsed / config.EFFECT_CYCLE_SECONDS)) % len(EFFECTS)
        return EFFECTS[idx]

    def apply(self, frame):
        """Render the box onto the frame: live outline while framing,
        cycling effect while locked."""
        if self._corners is None:
            return
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = self._rect()
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, w), min(y1, h)

        if self.state is BoxState.FRAMING:
            cv2.rectangle(frame, (x0, y0), (x1, y1), _WHITE, 2)
            for cx, cy in self._corners:
                cv2.circle(frame, (cx, cy), 8, _WHITE, 2)
        elif self.state is BoxState.LOCKED and x1 > x0 and y1 > y0:
            name, fn = self._current_effect()
            frame[y0:y1, x0:x1] = fn(frame[y0:y1, x0:x1])
            cv2.rectangle(frame, (x0, y0), (x1, y1), _WHITE, 1)
            cv2.putText(frame, name, (x0 + 6, max(y0 - 8, 16)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, _WHITE, 2)
