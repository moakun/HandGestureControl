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
    """Blend layer over frame with a soft halo around anything lit."""
    cv2.addWeighted(frame, 1.0, _halo(layer, sigma), strength, 0, dst=frame)
    cv2.add(frame, layer, dst=frame)


def draw_aura(frame, hands_landmarks, color):
    """Soft energy glow radiating from every detected hand."""
    if not hands_landmarks:
        return
    h, w = frame.shape[:2]
    layer = np.zeros_like(frame)
    for lms in hands_landmarks:
        pts = [(int(x * w), int(y * h)) for x, y, _ in lms]
        for a, b in lm.CONNECTIONS:
            cv2.line(layer, pts[a], pts[b], color, config.AURA_THICKNESS)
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

    def update_and_render(self, frame):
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


def draw_lightning(frame, p1, p2):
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
    add_glow(frame, layer, sigma=5.0, strength=flicker)
    cv2.polylines(frame, [main], False, (255, 255, 255), 1)  # white-hot core
