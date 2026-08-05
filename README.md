# Webcam Hand-Gesture Control

Point at your webcam and draw in the air. MediaPipe Hands supplies 21 hand
landmarks per frame; everything after detection — normalization, rule-based
classification, debouncing, actions, overlay — is built from scratch, per
[the project plan](hand-gesture-control-plan.md).

## Gestures (the Phase 0 spec)

| Gesture | Action | Type |
|---|---|---|
| ☝ Point (index only) | Draw with fingertip | continuous |
| 🤏 Pinch (thumb+index) | Stamp a dot | one-shot |
| ✌ Peace (index+middle) | Cycle brush color | one-shot |
| ✊ Fist | Toggle pause | one-shot |
| 🖐 **Open palm** | **Summon the Rasengan** | continuous |
| 🤘 Rock (index+pinky) | Clear canvas + remove box | one-shot |
| 🤏🤏 Both hands pinch | Frame an effect box | two-hand |
| ☝☝ Both hands point | Lightning between fingertips | two-hand |

**🌀 The Rasengan:** hold an open palm and a spinning chakra sphere rises
into place above it in about half a second, floating clear of your hand and
bobbing gently. It tracks your palm's orientation — turn your hand and the
sphere swings to stay on the finger side — and grows as your hand nears the
camera. Hold both palms open for one in each hand. Drop the pose and it
dissipates.

**Supernatural layer:** your hands radiate a glowing aura, drawn strokes are
neon light, sparks spray off your fingertip while drawing, pinch-stamps
detonate in a burst of embers, and pointing with both hands arcs flickering
lightning between your fingertips.

**The effect box:** pinch with both hands and a rectangle stretches between
your pinch points, tracking live. Release and it locks in place — the video
inside cycles through effects every few seconds: ghost → x-ray → night
vision → demon → thermal → invert → pixelate → edges → blur → posterize.
Frame a new box to replace it; the rock sign removes it.

Keyboard: `q` quit, `c` clear canvas.

![Rasengan](docs/rasengan.png)

## Run

```
pip install -r requirements.txt
python run.py
```

## Architecture

One module per pipeline stage ([gesture_control/](gesture_control/)):

1. [capture.py](gesture_control/capture.py) — webcam frames (mirrored).
2. [detector.py](gesture_control/detector.py) — MediaPipe Hands → 21 landmarks.
3. [features.py](gesture_control/features.py) — normalization (wrist origin,
   hand-size scale) + finger-extension and pinch features. Position- and
   distance-invariant.
4. [classifier.py](gesture_control/classifier.py) — deterministic rules →
   `Gesture` enum.
5. [state_machine.py](gesture_control/state_machine.py) — majority-vote
   debounce + edge-triggered events with cooldown. No flicker, no
   machine-gunning.
6. [actions.py](gesture_control/actions.py) /
   [overlay.py](gesture_control/overlay.py) — canvas effects composited onto
   the video, plus the HUD (gesture label, stability meter, color swatch).

Two-hand layer: [box.py](gesture_control/box.py) runs its own small state
machine (idle → framing → locked) with frame-count debounce, and
[effects.py](gesture_control/effects.py) holds the ROI filters the locked
box cycles through. While a two-hand gesture owns the hands, single-hand
actions are suppressed so framing a box never also stamps dots.

Supernatural layer: [magic.py](gesture_control/magic.py) — additive glow
compositing, the hand aura, the sparkle particle system, and
midpoint-displacement lightning with branches and flicker.

The pseudo-3D Rasengan lives in [rasengan.py](gesture_control/rasengan.py).
OpenCV has no 3D engine, so depth is faked the way a renderer would do by
hand: geometry is defined in real 3D unit-sphere coordinates and rotated
each frame by actual rotation matrices, then projected to 2D through a weak
perspective divide. Spiral arms with `z < 0` are drawn dimmer and thinner
so they visibly pass *behind* the core, and the sphere body gets a radial
falloff plus an offset specular highlight — that shading is what actually
sells the volume. Everything composites additively, so it reads as light
rather than a pasted sprite.

**Performance note:** each glowing effect used to run its own full-frame
blur, which capped the app at ~31 FPS with everything on screen.
`GlowAccumulator` now collects every effect into one layer and blurs once —
12.3 ms instead of 32 ms per frame, a 2.6× speedup, leaving real headroom
for MediaPipe. Halos are also computed at quarter resolution.

Placement uses the wrist→middle-knuckle vector as both the hand's size and
its facing direction, so the sphere is offset along the fingers rather than
pinned to the palm center — that keeps your hand visible under it and makes
it swing correctly when you rotate your wrist. `RASENGAN_HOVER` must stay
larger than `RASENGAN_SIZE` or the sphere swallows the hand.

Intensity/behavior knobs live in [config.py](gesture_control/config.py)
(`AURA_INTENSITY = 0` turns the aura off; `RASENGAN_*` controls size, hover
distance, spin, charge time, arm count, and colors).

All thresholds live in [config.py](gesture_control/config.py) — tune there if
recognition is off in your lighting.

## Next (Phase 5, optional)

- Small KNN/MLP classifier on the normalized features once rules feel limiting.
- Dynamic gestures (swipe, wave, pinch-and-drag) via a temporal buffer.
