"""General 3D math: coordinate conversion, rotations and smoothing.

Nothing in here knows about bodies or VRChat - it's plain vectors and matrices.

Coordinate systems
------------------
MediaPipe world landmarks:  metres, origin between the hips,
                            x = image right, y = DOWN, z = AWAY from camera.
Unity / VRChat:             metres, left-handed,
                            x = player's right, y = UP, z = player's forward.

With the player facing the camera, every axis is simply flipped (see to_unity).
"""

import math

import numpy as np


# --- Coordinates ----------------------------------------------------------
def to_unity(world_landmarks):
    """MediaPipe world landmarks -> (33, 3) numpy array in Unity coordinates."""
    points = np.array([[lm.x, lm.y, lm.z] for lm in world_landmarks], dtype=np.float64)
    return -points


def midpoint(points, a, b):
    return (points[a] + points[b]) * 0.5


def normalize(v):
    length = np.linalg.norm(v)
    return v / length if length > 1e-8 else v


# --- Rotations ------------------------------------------------------------
# A rotation is stored as a 3x3 matrix whose columns are the object's own
# right, up and forward directions.

def rotation_from_right_up(right, up):
    """Build a rotation from a 'right' and an 'up' direction. 'up' wins if they disagree."""
    u = normalize(up)
    r = normalize(right - np.dot(right, u) * u)
    f = np.cross(r, u)  # in Unity's left-handed system: right x up = forward
    return np.column_stack([r, u, f])


def rotation_from_forward_up(forward, up):
    """Build a rotation from a 'forward' and an 'up' direction. 'forward' wins."""
    f = normalize(forward)
    u = normalize(up - np.dot(up, f) * f)
    r = np.cross(u, f)  # up x forward = right
    return np.column_stack([r, u, f])


def rotation_to_unity_euler(m):
    """Rotation matrix -> Euler angles in degrees, in the order VRChat expects (Z, then X, then Y)."""
    x = math.asin(max(-1.0, min(1.0, -m[1, 2])))
    if abs(m[1, 2]) < 0.9999:
        y = math.atan2(m[0, 2], m[2, 2])
        z = math.atan2(m[1, 0], m[1, 1])
    else:  # looking straight up or down: y and z describe the same turn
        y = math.atan2(-m[2, 0], m[0, 0])
        z = 0.0
    return [math.degrees(x), math.degrees(y), math.degrees(z)]


def rotation_between(a, b):
    """Smallest rotation matrix that turns direction a into direction b."""
    a, b = normalize(a), normalize(b)
    axis, cos_angle = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(axis) < 1e-6:
        return np.eye(3)
    k = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + k + k @ k * (1.0 / (1.0 + cos_angle))  # Rodrigues' formula


# --- Smoothing ------------------------------------------------------------
class OneEuroFilter:
    """Removes jitter while staying responsive.

    Slow movement -> heavy smoothing (no shaking when you stand still).
    Fast movement -> light smoothing (little lag when you kick or step).

    min_cutoff: lower = smoother but laggier.   beta: higher = less lag on fast moves.
    """

    DERIVATIVE_CUTOFF = 1.0

    def __init__(self, min_cutoff=1.0, beta=0.3):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.reset()

    def reset(self):
        """Forget the past, e.g. after the camera view or calibration changed."""
        self._last_value = None
        self._last_speed = None
        self._last_time = None

    @staticmethod
    def _blend_factor(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, value, timestamp):
        if self._last_value is None:
            self._last_value = value.copy()
            self._last_speed = np.zeros_like(value)
            self._last_time = timestamp
            return value

        dt = max(timestamp - self._last_time, 1e-3)

        speed = (value - self._last_value) / dt
        a = self._blend_factor(self.DERIVATIVE_CUTOFF, dt)
        speed = a * speed + (1 - a) * self._last_speed

        cutoff = self.min_cutoff + self.beta * np.abs(speed)
        a = self._blend_factor(cutoff, dt)
        smoothed = a * value + (1 - a) * self._last_value

        self._last_value, self._last_speed, self._last_time = smoothed, speed, timestamp
        return smoothed
