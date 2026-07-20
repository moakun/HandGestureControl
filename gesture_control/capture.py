"""Stage 1 — webcam capture."""

import cv2

from . import config


class Capture:
    def __init__(self, camera_index: int = config.CAMERA_INDEX):
        # CAP_DSHOW avoids the multi-second MSMF startup delay on Windows.
        self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {camera_index}")

    def read(self):
        """Return a mirrored BGR frame, or None if the camera dropped out."""
        ok, frame = self.cap.read()
        if not ok:
            return None
        return cv2.flip(frame, 1)  # mirror so on-screen motion matches yours

    def release(self):
        self.cap.release()
