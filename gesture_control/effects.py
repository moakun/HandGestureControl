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


def ghost(roi):
    """Spectral negative: soft, blue-white, like peering into the spirit realm."""
    g = 255 - cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (0, 0), 3)
    out = np.empty_like(roi)
    out[:, :, 0] = g
    out[:, :, 1] = (g * 0.75).astype(np.uint8)
    out[:, :, 2] = (g * 0.5).astype(np.uint8)
    return out


def xray(roi):
    g = 255 - cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(g, cv2.COLORMAP_BONE)


def night_vision(roi):
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    g = cv2.convertScaleAbs(g, alpha=1.6, beta=20)
    noise = np.random.randint(0, 30, g.shape, dtype=np.uint8)
    g = cv2.add(g, noise)
    out = np.zeros_like(roi)
    out[:, :, 1] = g
    return out


def demon(roi):
    """Everything bathed in red, contours burning white-hot."""
    out = roi.copy()
    out[:, :, 0] //= 3
    out[:, :, 1] //= 3
    e = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 60, 140)
    out[e > 0] = (220, 220, 255)
    return out


EFFECTS: list[tuple[str, callable]] = [
    ("ghost", ghost),
    ("x-ray", xray),
    ("night vision", night_vision),
    ("demon", demon),
    ("thermal", thermal),
    ("invert", invert),
    ("pixelate", pixelate),
    ("edges", edges),
    ("blur", blur),
    ("posterize", posterize),
]
