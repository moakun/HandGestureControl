"""Pseudo-3D Rasengan — a spinning chakra sphere that sits on your palm.

OpenCV has no 3D engine, so depth is faked the way a renderer would do it
by hand:

  * geometry lives in real 3D (unit-sphere coordinates) and is rotated by
    actual rotation matrices each frame, then projected to 2D with a weak
    perspective divide;
  * anything with z < 0 is behind the sphere's core and is drawn dimmer and
    thinner, so the spiral arms visibly pass *behind* the ball;
  * the sphere body is shaded with a radial falloff plus an offset specular
    highlight, which is what actually sells volume;
  * everything composites additively as light, so it reads as energy rather
    than a pasted sprite.

The whole thing is scaled by `hand_scale`, so it grows as your hand comes
closer to the camera.
"""

import math
import time

import cv2
import numpy as np

from . import config
from .magic import add_glow

_TWO_PI = 2.0 * math.pi


def _rotation(yaw, pitch, roll):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return rz @ rx @ ry


def _spiral_points(turns, n, phase, tilt):
    """A helix wrapped over a sphere — one chakra arm, in 3D unit coords."""
    t = np.linspace(0.0, 1.0, n)
    theta = t * _TWO_PI * turns + phase
    # z sweeps pole to pole; radius follows the sphere's cross-section.
    z = np.cos(t * math.pi)
    r = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
    pts = np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1)
    return pts @ _rotation(0.0, tilt, 0.0).T


def _project(pts3, center, radius):
    """Weak perspective: nearer points (z>0) swell slightly."""
    depth = 1.0 / (1.0 + config.RASENGAN_PERSPECTIVE * (1.0 - pts3[:, 2]))
    x = center[0] + pts3[:, 0] * radius * depth
    y = center[1] + pts3[:, 1] * radius * depth
    return np.stack([x, y], axis=1).astype(np.int32), pts3[:, 2]


def _sphere_sprite(radius, core, rim, t):
    """Shaded energy ball: bright core, falloff to rim, specular highlight,
    plus a little animated turbulence so it churns."""
    size = radius * 2
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = radius
    nx = (xx - cx) / radius
    ny = (yy - cy) / radius
    d2 = nx * nx + ny * ny
    inside = d2 <= 1.0

    # Radial falloff — dense core fading to a soft edge.
    body = np.clip(1.0 - d2, 0.0, 1.0) ** 1.6

    # Churning turbulence, cheap: two rotating sinusoids in polar space.
    ang = np.arctan2(ny, nx)
    rad = np.sqrt(np.clip(d2, 0, 1))
    swirl = (np.sin(ang * 3 + t * 6.0 - rad * 9.0) * 0.5 + 0.5) * 0.35
    body = np.clip(body * (0.75 + swirl), 0.0, 1.0)

    # Specular highlight, offset up-left as if lit from that side.
    hx, hy = nx + 0.35, ny + 0.35
    spec = np.exp(-(hx * hx + hy * hy) * 7.0) * 0.9

    body = np.where(inside, body, 0.0)
    spec = np.where(inside, spec, 0.0)

    sprite = np.zeros((size, size, 3), dtype=np.float32)
    for c in range(3):
        sprite[:, :, c] = body * rim[c] + spec * core[c]
    return np.clip(sprite, 0, 255).astype(np.uint8)


def _blit_add(dst, src, center):
    """Additively blend `src` onto `dst`, clipped at the frame edges."""
    h, w = dst.shape[:2]
    sh, sw = src.shape[:2]
    x0, y0 = center[0] - sw // 2, center[1] - sh // 2
    dx0, dy0 = max(x0, 0), max(y0, 0)
    dx1, dy1 = min(x0 + sw, w), min(y0 + sh, h)
    if dx0 >= dx1 or dy0 >= dy1:
        return
    sx0, sy0 = dx0 - x0, dy0 - y0
    region = dst[dy0:dy1, dx0:dx1]
    patch = src[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
    cv2.add(region, patch, dst=region)


class Rasengan:
    """Charge-up, spin, and render. One instance per hand slot."""

    def __init__(self):
        self._charge = 0.0          # 0 -> 1 as the sphere forms
        self._spin = 0.0            # accumulated rotation
        self._bob = 0.0             # phase of the idle float
        self._last = time.monotonic()
        self._orbit_phase = np.random.uniform(0, _TWO_PI, config.RASENGAN_ORBITERS)

    @property
    def active(self) -> bool:
        return self._charge > 0.01

    @property
    def charge(self) -> float:
        return self._charge

    def update(self, forming: bool):
        """Advance charge/spin. `forming` is True while the palm is held."""
        now = time.monotonic()
        dt = min(now - self._last, 0.05)
        self._last = now
        rate = 1.0 / max(config.RASENGAN_CHARGE_SECONDS, 1e-3)
        self._charge += (rate if forming else -rate * 2.0) * dt
        self._charge = float(np.clip(self._charge, 0.0, 1.0))
        # Spins up as it charges.
        self._spin += dt * config.RASENGAN_SPIN_SPEED * (0.35 + self._charge)
        self._orbit_phase += dt * config.RASENGAN_ORBIT_SPEED
        self._bob += dt * config.RASENGAN_BOB_SPEED

    def anchor(self, feats):
        """Where the sphere floats: out from the palm along the fingers, so
        it hovers above an open hand instead of covering it. Rises into
        place as it charges, and bobs gently once formed."""
        hover = config.RASENGAN_HOVER * self._charge
        cx, cy = feats.above_palm(hover)
        bob = math.sin(self._bob) * config.RASENGAN_BOB * feats.hand_scale
        dx, dy = feats.palm_direction
        return int(cx + dx * bob), int(cy + dy * bob)

    def render(self, frame, feats, glow=None):
        if not self.active:
            return
        center = self.anchor(feats)
        hand_scale = feats.hand_scale
        # Ease-out so it pops into existence rather than growing linearly.
        grow = 1.0 - (1.0 - self._charge) ** 2
        radius = int(max(hand_scale * config.RASENGAN_SIZE * grow, 6))
        core = config.RASENGAN_CORE_COLOR
        rim = config.RASENGAN_RIM_COLOR

        layer = np.zeros_like(frame)

        # --- 1. shaded sphere body ---
        sprite = _sphere_sprite(radius, core, rim, self._spin)
        _blit_add(layer, (sprite * grow).astype(np.uint8), center)

        # --- 2. 3D spiral arms, depth-sorted ---
        rot = _rotation(self._spin, config.RASENGAN_TILT, self._spin * 0.5)
        for arm in range(config.RASENGAN_ARMS):
            phase = _TWO_PI * arm / config.RASENGAN_ARMS
            pts3 = _spiral_points(config.RASENGAN_TURNS, 90, phase,
                                  config.RASENGAN_TILT) @ rot.T
            pts2, zs = _project(pts3, center, radius * 1.06)
            # Draw as short segments so each can be shaded by its own depth.
            for i in range(len(pts2) - 1):
                z = (zs[i] + zs[i + 1]) * 0.5
                front = z >= 0
                shade = (0.55 + 0.45 * z) if front else (0.22 + 0.18 * (1 + z))
                shade *= grow
                col = tuple(int(c * shade) for c in (core if front else rim))
                cv2.line(layer, tuple(pts2[i]), tuple(pts2[i + 1]), col,
                         2 if front else 1, cv2.LINE_AA)

        # --- 3. orbiting particles on real 3D orbits ---
        for i, ph in enumerate(self._orbit_phase):
            incl = config.RASENGAN_TILT + (i % 3 - 1) * 0.5
            p = np.array([math.cos(ph), math.sin(ph), 0.0])
            p = _rotation(0.0, incl, i * 0.7) @ p
            depth = 1.0 / (1.0 + config.RASENGAN_PERSPECTIVE * (1.0 - p[2]))
            r = radius * 1.25 * depth
            px = int(center[0] + p[0] * r)
            py = int(center[1] + p[1] * r)
            shade = (0.6 + 0.4 * p[2]) * grow
            size = max(1, int((3 if p[2] >= 0 else 2) * grow))
            cv2.circle(layer, (px, py),
                       size, tuple(int(c * shade) for c in core), -1)

        if glow is not None:
            glow.add(layer, config.RASENGAN_GLOW * grow)
        else:
            add_glow(frame, layer, sigma=config.RASENGAN_GLOW_SIGMA,
                     strength=config.RASENGAN_GLOW * grow)
