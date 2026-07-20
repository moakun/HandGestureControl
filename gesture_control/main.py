"""Main loop: capture -> detect -> features -> classify -> debounce -> act -> render."""

import time

import cv2

from . import classifier, features, overlay
from .actions import ActionSystem
from .box import BoxController
from .capture import Capture
from .classifier import Gesture
from .detector import HandDetector
from .state_machine import Debouncer, EventGate


def run():
    cam = Capture()
    detector = HandDetector()
    debouncer = Debouncer()
    gate = EventGate()
    box = BoxController()
    actions = None
    prev_time = time.monotonic()
    fps = 0.0

    try:
        while True:
            frame = cam.read()
            if frame is None:
                break
            if actions is None:
                actions = ActionSystem(frame.shape)

            hands = detector.detect(frame)
            hand_feats = [features.extract(h, frame.shape) for h in hands]
            raw_gestures = [classifier.classify(f) for f in hand_feats]

            # Two-hand box: feed the pinch points of every pinching hand.
            if not actions.paused:
                pinch_pts = [f.pinch_point for f, g in zip(hand_feats, raw_gestures)
                             if g is Gesture.PINCH]
                box.update(pinch_pts)

            # Single-hand pipeline on the primary hand — muted while the
            # two-hand gesture owns the pinch.
            feats = hand_feats[0] if hand_feats else None
            raw = raw_gestures[0] if raw_gestures else Gesture.NONE
            if box.capturing:
                raw = Gesture.NONE

            stable = debouncer.update(raw)
            event = gate.update(stable)
            actions.apply(stable, event, feats)
            if event is Gesture.OPEN_PALM and not actions.paused:
                box.clear()

            box.apply(frame)          # effect on the live video first
            actions.composite(frame)  # then canvas strokes on top
            for h in hands:
                overlay.draw_skeleton(frame, h)
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - prev_time, 1e-6)
            prev_time = now
            overlay.draw_hud(frame, raw, stable, debouncer.vote_fraction(stable),
                             actions.color, actions.paused, actions.last_action, fps)

            cv2.imshow("Hand Gesture Control", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                actions.clear()
                box.clear()
    finally:
        cam.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
