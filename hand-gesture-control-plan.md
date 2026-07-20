# Webcam Hand-Gesture Control — Project Plan

A computer-vision project: the webcam detects your hands, classifies what
they're doing, and triggers actions that render back onto the video feed.

---

## Core architectural decision: don't build the detector from scratch

Hand landmark detection is a solved, heavily optimized problem.
**MediaPipe Hands** gives you 21 3D landmarks per hand at 30+ FPS on CPU,
trained on data you don't have and can't cheaply collect. Rolling your own
detector means building a dataset, a model, and training infra just to end up
with something strictly worse.

Let MediaPipe hand you the landmarks. Build **everything after detection** —
the gesture logic, state machine, and action system — from scratch. That's
where the project actually lives and where custom work pays off.

---

## The decision that defines the whole project

The difficulty is entirely determined by one fork:

- **Static gestures** — single-frame poses (fist, open palm, pointing, pinch,
  peace sign). Classify one frame at a time. Easy-to-medium. **Start here.**
- **Dynamic gestures** — motion over time (swipe, wave, pinch-and-drag,
  circle). Needs temporal buffering and a sequence model or motion heuristics.
  Meaningfully harder.

Get the full pipeline working end-to-end on 3–4 static poses first, *then* add
dynamic gestures once the plumbing is proven. Dynamic-from-day-one is how these
projects stall.

---

## Stack

**Python + OpenCV + MediaPipe.** Fastest path to a working prototype, richest
ecosystem.

A browser build (MediaPipe.js + TensorFlow.js + Canvas) is a legitimate
alternative *if* the end goal is a shareable web app — the overlay rendering is
nicer in Canvas. But for learning the CV pipeline, do Python first. Don't split
focus.

---

## The pipeline

Six stages, each a clean module:

1. **Capture** — `cv2.VideoCapture` grabs frames. Trivial.
2. **Detection** — MediaPipe Hands → 21 landmarks per hand, per frame.
3. **Feature extraction** — the part people skip and then wonder why their
   classifier is garbage. Raw pixel coordinates are useless: they change with
   where your hand is and how close it is to the camera. You **must** normalize:
   - Translate so the wrist is the origin.
   - Scale by hand size (e.g. wrist-to-middle-finger-MCP distance).
   - Derive features from the normalized landmarks: which fingers are extended,
     inter-fingertip distances, joint angles.

   Now a fist looks like a fist anywhere in frame, at any distance.
4. **Classification** — two routes:
   - **Rule-based** (start here): count extended fingers, check thumb-index
     pinch distance. Zero training, deterministic, covers most discrete poses.
   - **Small ML classifier** (later): KNN or a tiny MLP on your normalized
     features, once rules get unwieldy. Skip deep learning until you actually
     need it.
5. **Gesture → action mapping (state machine)** — where naive projects die.
   Per-frame predictions *flicker* (FIST, FIST, OPEN, FIST from noise). Never
   fire an action on a raw frame:
   - Require a gesture to hold stable for N frames (majority vote / confidence
     threshold).
   - Add a **cooldown** so one gesture doesn't trigger 30× per second.

   This debouncing layer separates a demo from a toy.
6. **Action + overlay** — execute the effect and draw it back onto the frame
   (`cv2` drawing or blit an effect). This is your "seen on the cam video"
   layer.

---

## Phased build

| Phase | Goal | Output |
|-------|------|--------|
| **0 — Scope** | Write the exact gesture→action list *before coding*. This list is your spec. | e.g. open palm = clear, pinch = draw dot at fingertip, fist = pause |
| **1 — Skeleton** | Webcam → MediaPipe → draw the 21 landmarks on the video. Confirms the capture/detect/render loop. | ~30 lines, landmarks visible |
| **2 — Features + rules** | Normalize landmarks, print detected gesture name on screen. No actions yet. | Stable recognition |
| **3 — State machine** | Add debounce + cooldown. Fix flicker before it becomes load-bearing. | No machine-gunning |
| **4 — Actions + overlay** | Wire gestures to real on-frame effects. | Working project |
| **5 — (optional) ML / dynamic** | Add ML classifier and/or dynamic gestures. | Only if rules aren't enough |

---

## Where it'll break (pre-warned)

- **Skipping normalization** → classifier works at one distance, fails at
  another.
- **No debouncing** → actions machine-gun on every frame.
- **Dynamic gestures too early** → temporal complexity before the basics work.
- **Lighting / background** — MediaPipe is robust but not magic; test in your
  actual lighting.

---

## Immediate next step

Nail down **Phase 0** — the exact gesture list. That single decision drives the
feature extraction and state machine design. Everything else follows from it.
