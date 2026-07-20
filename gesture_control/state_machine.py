"""Stage 5 — debounce + cooldown.

Per-frame predictions flicker (FIST, FIST, OPEN, FIST from noise), so
actions never fire on a raw frame. A gesture must win a majority vote over
a sliding window to become "stable", one-shot actions fire only on the
transition into a stable gesture, and a cooldown stops a held pose from
re-triggering.
"""

import time
from collections import Counter, deque

from . import config
from .classifier import Gesture


class Debouncer:
    """Majority vote over the last DEBOUNCE_WINDOW raw predictions."""

    def __init__(self):
        self._history = deque(maxlen=config.DEBOUNCE_WINDOW)
        self.stable = Gesture.NONE

    def update(self, raw: Gesture) -> Gesture:
        self._history.append(raw)
        gesture, votes = Counter(self._history).most_common(1)[0]
        if votes >= config.DEBOUNCE_MIN_VOTES:
            self.stable = gesture
        return self.stable

    def vote_fraction(self, gesture: Gesture) -> float:
        """How close `gesture` is to stability — drives the HUD meter."""
        if not self._history:
            return 0.0
        return sum(g is gesture for g in self._history) / self._history.maxlen


class EventGate:
    """Turns stable gestures into one-shot events (edge + cooldown)."""

    def __init__(self):
        self._previous = Gesture.NONE
        self._last_fired: dict[Gesture, float] = {}

    def update(self, stable: Gesture) -> Gesture | None:
        """Return the gesture as an event if it just became stable and is
        off cooldown, else None."""
        event = None
        now = time.monotonic()
        if stable is not self._previous and stable is not Gesture.NONE:
            last = self._last_fired.get(stable, 0.0)
            if now - last >= config.COOLDOWN_SECONDS:
                self._last_fired[stable] = now
                event = stable
        self._previous = stable
        return event
