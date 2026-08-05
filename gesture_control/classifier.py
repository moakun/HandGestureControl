"""Stage 4 — rule-based gesture classification.

Deterministic rules over the normalized features. No training needed for
these five discrete poses; a small ML classifier (Phase 5) only becomes
worthwhile once rules get unwieldy.
"""

from enum import Enum

from . import config
from .features import HandFeatures


class Gesture(Enum):
    NONE = "none"
    POINT = "point"
    PINCH = "pinch"
    PEACE = "peace"
    FIST = "fist"
    OPEN_PALM = "open palm"
    ROCK = "rock"


def classify(f: HandFeatures) -> Gesture:
    thumb, index, middle, ring, pinky = f.fingers_extended

    # Pinch first: thumb+index touching would otherwise misread as a
    # partial point/fist depending on the other fingers.
    if f.pinch_distance < config.PINCH_THRESHOLD:
        return Gesture.PINCH
    # Rock sign before POINT: both need index up, rock adds the pinky.
    if index and pinky and not middle and not ring:
        return Gesture.ROCK
    if index and not middle and not ring and not pinky:
        return Gesture.POINT
    if index and middle and not ring and not pinky:
        return Gesture.PEACE
    if f.extended_count == 0:
        return Gesture.FIST
    if index and middle and ring and pinky and thumb:
        return Gesture.OPEN_PALM
    return Gesture.NONE
