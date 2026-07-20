"""Phase 0 spec + all tunable thresholds in one place.

Gesture -> action mapping:
    POINT      (index only)          -> draw with fingertip   (continuous)
    PINCH      (thumb+index close)   -> stamp dot at pinch    (one-shot)
    PEACE      (index+middle)        -> cycle brush color     (one-shot)
    FIST       (no fingers)          -> toggle pause          (one-shot)
    OPEN_PALM  (all five fingers)    -> clear canvas + box    (one-shot)

Two-hand gesture:
    BOTH HANDS PINCH -> frame a box between the two pinch points; release
    locks it and the video inside cycles through effects.
"""

# --- capture ---
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# --- detection (MediaPipe Hands) ---
MAX_NUM_HANDS = 2
MIN_DETECTION_CONFIDENCE = 0.6
MIN_TRACKING_CONFIDENCE = 0.5

# --- feature extraction / classification ---
# Pinch fires when thumb-tip to index-tip distance (in hand-size units,
# i.e. after normalization) drops below this.
PINCH_THRESHOLD = 0.35
# A finger counts as extended when its tip is this factor farther from the
# wrist than its PIP joint (normalized space).
EXTENDED_RATIO = 1.15
# Thumb counts as extended when its tip is at least this far (hand-size
# units) from the index MCP knuckle.
THUMB_EXTENDED_DIST = 0.7

# --- state machine (debounce + cooldown) ---
# A gesture must win the majority vote over this many recent frames...
DEBOUNCE_WINDOW = 7
# ...appearing at least this many times, before it counts as stable.
DEBOUNCE_MIN_VOTES = 5
# Seconds before the same one-shot action may fire again.
COOLDOWN_SECONDS = 1.0

# --- two-hand effect box ---
# Both hands must pinch for this many consecutive frames to start framing...
BOX_ENGAGE_FRAMES = 4
# ...and stop pinching for this many frames before the box locks in place.
BOX_RELEASE_FRAMES = 6
# Boxes smaller than this (pixels per side) are treated as accidental.
BOX_MIN_SIDE = 50
# Seconds each effect stays before the box content switches to the next.
EFFECT_CYCLE_SECONDS = 2.5

# --- supernatural rendering ---
AURA_INTENSITY = 0.55     # 0 disables the hand glow
AURA_THICKNESS = 14
SPARKLES_PER_FRAME = 5    # emitted from the fingertip while drawing
SPARKLE_MAX = 400
SPARKLE_GRAVITY = 350.0   # px/s^2
SPARKLE_LIFE = (0.35, 0.9)  # seconds, random per particle
LIGHTNING_COLOR = (255, 190, 120)  # BGR — electric blue
LIGHTNING_DISPLACE = 70   # jaggedness of the arc

# --- actions / overlay ---
BRUSH_COLORS = [  # BGR
    (80, 220, 80),    # green
    (80, 160, 255),   # orange
    (255, 120, 80),   # blue
    (200, 80, 255),   # pink
    (60, 230, 255),   # yellow
]
BRUSH_THICKNESS = 6
STAMP_RADIUS = 14
