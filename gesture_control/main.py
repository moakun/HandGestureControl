"""Main loop: capture -> detect -> features -> classify -> debounce -> act -> render."""

import time

import cv2

from . import classifier, config, features, magic, overlay
from .actions import ActionSystem
from .box import BoxController
from .capture import Capture
from .classifier import Gesture
from .detector import HandDetector
from .magic import Sparkles
from .rasengan import Rasengan
from .state_machine import Debouncer, EventGate


def run():
    cam = Capture()
    detector = HandDetector()
    debouncer = Debouncer()
    gate = EventGate()
    box = BoxController()
    sparkles = Sparkles()
    # One sphere per hand slot, so both hands can hold a Rasengan.
    rasengans = [Rasengan() for _ in range(config.MAX_NUM_HANDS)]
    actions = None
    glow = None  # shared glow accumulator; sized on the first frame
    prev_time = time.monotonic()
    fps = 0.0

    try:
        while True:
            frame = cam.read()
            if frame is None:
                break
            if actions is None:
                actions = ActionSystem(frame.shape)
                glow = magic.GlowAccumulator(frame.shape)
            glow.reset()

            hands = detector.detect(frame)
            hand_feats = [features.extract(h, frame.shape) for h in hands]
            raw_gestures = [classifier.classify(f) for f in hand_feats]

            # Two-hand box: feed the pinch points of every pinching hand.
            if not actions.paused:
                pinch_pts = [f.pinch_point for f, g in zip(hand_feats, raw_gestures)
                             if g is Gesture.PINCH]
                box.update(pinch_pts)

            # Two-hand lightning: both hands pointing.
            lightning = (len(raw_gestures) >= 2
                         and raw_gestures[0] is Gesture.POINT
                         and raw_gestures[1] is Gesture.POINT
                         and not actions.paused and not box.capturing)

            # Single-hand pipeline on the primary hand — muted while a
            # two-hand gesture owns the hands.
            feats = hand_feats[0] if hand_feats else None
            raw = raw_gestures[0] if raw_gestures else Gesture.NONE
            if box.capturing or lightning:
                raw = Gesture.NONE

            stable = debouncer.update(raw)
            event = gate.update(stable)
            actions.apply(stable, event, feats)
            if event is Gesture.ROCK and not actions.paused:
                box.clear()
            if event is Gesture.PINCH and feats:
                sparkles.burst(feats.pinch_point, actions.color)

            # Rasengan: charges while a hand holds an open palm, decays
            # when released. Each hand slot keeps its own charge state.
            for i, ball in enumerate(rasengans):
                holding = (i < len(raw_gestures)
                           and raw_gestures[i] is Gesture.OPEN_PALM
                           and not actions.paused and not box.capturing)
                ball.update(holding)

            # --- render, back to front ---
            # Every glowing effect accumulates into `glow`; the expensive
            # blur then runs once for all of them.
            box.apply(frame)                    # effect on the live video
            magic.draw_aura(frame, hands, actions.color, glow)
            if lightning:
                magic.draw_lightning(frame, hand_feats[0].index_tip,
                                     hand_feats[1].index_tip, glow)
            actions.composite(frame, glow)      # neon canvas strokes
            if stable is Gesture.POINT and feats and not actions.paused:
                sparkles.spawn(feats.index_tip, actions.color)
            sparkles.update_and_render(frame, glow)
            for h in hands:
                overlay.draw_skeleton(frame, h)
            # Rasengan draws over the skeleton so it reads as an object held
            # in front of the palm.
            for i, ball in enumerate(rasengans):
                if ball.active and i < len(hand_feats):
                    f = hand_feats[i]
                    ball.render(frame, f.palm_center, f.hand_scale, glow)
                    if ball.charge > 0.9:
                        sparkles.spawn(f.palm_center,
                                       config.RASENGAN_CORE_COLOR, n=2)
            glow.composite(frame)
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
