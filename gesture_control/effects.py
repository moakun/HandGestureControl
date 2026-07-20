"""Video effects applied to the region inside a locked box.

Each effect takes a BGR ROI and returns a same-shaped BGR ROI.
"""

import cv2
import numpy as np


def invert(roi):
    return 255 - roi


def blur(roi):
    return cv2.GaussianBlur(roi, (31, 31), 0)


def pixelate(roi):
    h, w = roi.shape[:2]
    small = cv2.resize(roi, (max(1, w // 16), max(1, h // 16)),
                       interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def edges(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(gray, 60, 140)
    return cv2.cvtColor(e, cv2.COLOR_GRAY2BGR)


def thermal(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)


def posterize(roi):
    return (roi // 64) * 64 + 32


EFFECTS: list[tuple[str, callable]] = [
    ("invert", invert),
    ("blur", blur),
    ("pixelate", pixelate),
    ("edges", edges),
    ("thermal", thermal),
    ("posterize", posterize),
]
