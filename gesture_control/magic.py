"""Supernatural rendering: additive glow, hand aura, sparkle particles,
and lightning arcs between two pointing hands.

Everything renders onto a black "glow layer" that gets additively blended
over the video — black stays invisible, color becomes light.
"""

import random
import time

import cv2
import numpy as np

from . import config, detector as lm


def _halo(layer, sigma):
    """Blurred copy of a glow layer, computed at quarter res for speed."""
    h, w = layer.shape[:2]
    small = cv2.resize(layer, (max(w // 4, 1), max(h // 4, 1)))
    small = cv2.GaussianBlur(small, (0, 0), sigma)
    return cv2.resize(small, (w, h))


def add_glow(frame, layer, sigma=6.0, strength=1.0):
    """Blend layer over frame with a soft halo around anything lit.

    Standalone path — one blur per call. When several glowing effects are
    on screen at once, prefer GlowAccumulator: it blurs once for all of
    them, which is where the frame budget actually goes.
    """
    cv2.addWeighted(frame, 1.0, _halo(layer, sigma), strength, 0, dst=frame)
    cv2.add(frame, layer, dst=frame)


class GlowAccumulator:
    """Collects every glowing effect into one layer so the expensive blur
    runs once per frame instead of once per effect.

    Per-effect `strength` is baked in as the layer is added; the single
    shared halo is then blurred at one compromise sigma.
    """

    def __init__(self, frame_shape):
        self._layer = np.zeros(frame_shape, dtype=np.uint8)
        self._dirty = False

    def reset(self):
        if self._dirty:
            self._layer[:] = 0
            self._dirty = False

    def add(self, layer, strength=1.0):
        if strength >= 0.999:
            cv2.add(self._layer, layer, dst=self._layer)
        else:
            cv2.addWeighted(self._layer, 1.0, layer, strength, 0, dst=self._layer)
        self._dirty = True

    def composite(self, frame, sigma=7.0, strength=0.95):
        """One halo pass for everything accumulated this frame."""
        if not self._dirty:
            return
        cv2.addWeighted(frame, 1.0, _halo(self._layer, sigma), strength, 0,
                        dst=frame)
        cv2.add(frame, self._layer, dst=frame)


def draw_aura(frame, hands_landmarks, color, glow=None):
    """Soft energy glow radiating from every detected hand."""
    if not hands_landmarks or config.AURA_INTENSITY <= 0:
        return
    h, w = frame.shape[:2]
    layer = np.zeros_like(frame)
    for lms in hands_landmarks:
        pts = [(int(x * w), int(y * h)) for x, y, _ in lms]
        for a, b in lm.CONNECTIONS:
            cv2.line(layer, pts[a], pts[b], color, config.AURA_THICKNESS)
    if glow is not None:
        # Aura is halo-only (no crisp core), so it contributes to the
        # shared blur layer and never to the sharp overlay.
        glow.add(layer, config.AURA_INTENSITY)
    else:
        cv2.addWeighted(frame, 1.0, _halo(layer, 10), config.AURA_INTENSITY, 0,
                        dst=frame)


class Sparkles:
    """Tiny glowing embers that spray off the fingertip and fall away."""

    def __init__(self):
        self._particles = []  # [x, y, vx, vy, life, total_life, (b, g, r)]
        self._last_time = time.monotonic()

    def spawn(self, pos, color, n=config.SPARKLES_PER_FRAME):
        for _ in range(n):
            if len(self._particles) >= config.SPARKLE_MAX:
                break
            angle = random.uniform(0, 2 * np.pi)
            speed = random.uniform(30, 160)
            life = random.uniform(*config.SPARKLE_LIFE)
            self._particles.append([
                float(pos[0]), float(pos[1]),
                np.cos(angle) * speed, np.sin(angle) * speed - 40,
                life, life, color,
            ])

    def burst(self, pos, color, n=40):
        self.spawn(pos, color, n)

    def update_and_render(self, frame, glow=None):
        now = time.monotonic()
        dt = min(now - self._last_time, 0.05)
        self._last_time = now
        if not self._particles:
            return
        layer = np.zeros_like(frame)
        alive = []
        for p in self._particles:
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[3] += config.SPARKLE_GRAVITY * dt
            p[4] -= dt
            if p[4] <= 0:
                continue
            alive.append(p)
            fade = p[4] / p[5]
            b, g, r = p[6]
            col = (int(b * fade), int(g * fade), int(r * fade))
            cv2.circle(layer, (int(p[0]), int(p[1])),
                       max(1, int(3 * fade)), col, -1)
        self._particles = alive
        if glow is not None:
            glow.add(layer, 0.8)
        else:
            add_glow(frame, layer, sigma=3.0, strength=0.8)


def _bolt(p1, p2, displace, rng):
    """Midpoint-displacement polyline: the classic jagged lightning shape."""
    pts = [np.array(p1, dtype=float), np.array(p2, dtype=float)]
    d = displace
    for _ in range(4):
        refined = [pts[0]]
        for a, b in zip(pts, pts[1:]):
            direction = b - a
            normal = np.array([-direction[1], direction[0]])
            norm = np.linalg.norm(normal)
            if norm > 1e-6:
                normal /= norm
            mid = (a + b) / 2 + normal * rng.uniform(-d, d)
            refined += [mid, b]
        pts = refined
        d *= 0.5
    return np.array(pts, dtype=np.int32)


def draw_lightning(frame, p1, p2, glow=None):
    """Flickering electric arc between two points, with side branches."""
    rng = random.Random()
    layer = np.zeros_like(frame)
    main = _bolt(p1, p2, config.LIGHTNING_DISPLACE, rng)
    cv2.polylines(layer, [main], False, config.LIGHTNING_COLOR, 3)
    # Branches: short offshoots from random points along the main bolt.
    for _ in range(rng.randint(2, 4)):
        start = main[rng.randrange(len(main) // 4, 3 * len(main) // 4)]
        end = start + np.array([rng.randint(-90, 90), rng.randint(-90, 90)])
        branch = _bolt(tuple(start), tuple(end), 25, rng)
        cv2.polylines(layer, [branch], False, config.LIGHTNING_COLOR, 1)
    flicker = rng.uniform(0.55, 1.0)
    if glow is not None:
        glow.add(layer, flicker)
    else:
        add_glow(frame, layer, sigma=5.0, strength=flicker)
    cv2.polylines(frame, [main], False, (255, 255, 255), 1)  # white-hot core
