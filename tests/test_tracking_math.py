"""Tests for the math that turns body landmarks into VRChat trackers.

Run with:  python -m pytest tests
"""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fbt import landmarks as lm
from fbt.body import calibrate, compute_trackers, measure_height
from fbt.pose_math import OneEuroFilter, rotation_to_unity_euler, to_unity


class Landmark:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


def standing_person_mediapipe():
    """A person standing straight, facing the camera, in MediaPipe world coordinates."""
    p = np.zeros((33, 3))
    p[lm.LEFT_EAR], p[lm.RIGHT_EAR] = [0.07, -0.62, 0.05], [-0.07, -0.62, 0.05]
    p[lm.LEFT_SHOULDER], p[lm.RIGHT_SHOULDER] = [0.18, -0.45, 0], [-0.18, -0.45, 0]
    p[lm.LEFT_ELBOW], p[lm.RIGHT_ELBOW] = [0.2, -0.2, 0], [-0.2, -0.2, 0]
    p[lm.LEFT_WRIST], p[lm.RIGHT_WRIST] = [0.2, 0, 0], [-0.2, 0, 0]
    p[lm.LEFT_HIP], p[lm.RIGHT_HIP] = [0.1, 0, 0], [-0.1, 0, 0]
    p[lm.LEFT_KNEE], p[lm.RIGHT_KNEE] = [0.1, 0.45, 0], [-0.1, 0.45, 0]
    p[lm.LEFT_ANKLE], p[lm.RIGHT_ANKLE] = [0.1, 0.85, 0], [-0.1, 0.85, 0]
    p[lm.LEFT_HEEL], p[lm.RIGHT_HEEL] = [0.1, 0.9, 0.05], [-0.1, 0.9, 0.05]
    p[lm.LEFT_TOE], p[lm.RIGHT_TOE] = [0.1, 0.9, -0.15], [-0.1, 0.9, -0.15]
    return p


def standing_person_unity():
    return to_unity([Landmark(*row) for row in standing_person_mediapipe()])


def unity_rotation(x, y, z):
    """Rotation matrix built the way Unity does it: Z first, then X, then Y."""
    x, y, z = map(math.radians, (x, y, z))
    rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    return ry @ rx @ rz


@pytest.mark.parametrize("angles", [(10, 20, 30), (-40, 170, 5), (80, -60, -120), (0, 0, 0)])
def test_euler_angles_match_unity(angles):
    assert np.allclose(rotation_to_unity_euler(unity_rotation(*angles)), angles, atol=1e-6)


def test_left_is_left_and_up_is_up():
    p = standing_person_unity()
    assert p[lm.LEFT_HIP][0] < 0 < p[lm.RIGHT_HIP][0]          # player's left = -x
    assert p[lm.LEFT_EAR][1] > p[lm.LEFT_HIP][1] > p[lm.LEFT_ANKLE][1]  # head above feet
    assert p[lm.LEFT_TOE][2] > p[lm.LEFT_HEEL][2]               # toes point forward (+z)


def test_standing_person_has_neutral_rotations():
    trackers = compute_trackers(standing_person_unity())
    for name in ("hip", "chest", "lfoot", "rfoot"):
        assert np.allclose(rotation_to_unity_euler(trackers[name][1]), 0, atol=1e-6), name


def test_measure_height():
    assert measure_height(standing_person_unity()) == pytest.approx(1.65, abs=0.01)


def test_calibration_undoes_camera_tilt():
    p = standing_person_unity()
    a = math.radians(30)
    camera_tilt = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    tilted = p @ camera_tilt.T

    tilt, scale, angle, measured = calibrate(tilted, real_height_m=1.80)
    straightened = tilted @ tilt.T

    ears = (tilted[lm.LEFT_EAR] + tilted[lm.RIGHT_EAR]) / 2
    ankles = (tilted[lm.LEFT_ANKLE] + tilted[lm.RIGHT_ANKLE]) / 2
    body_up = (ears - ankles) / np.linalg.norm(ears - ankles)
    assert angle == pytest.approx(math.degrees(math.acos(body_up[1])), abs=1e-3)
    assert measured == pytest.approx(measure_height(p), abs=0.01)
    assert scale == pytest.approx(1.80 / measured)
    ears = (straightened[lm.LEFT_EAR] + straightened[lm.RIGHT_EAR]) / 2
    ankles = (straightened[lm.LEFT_ANKLE] + straightened[lm.RIGHT_ANKLE]) / 2
    assert np.allclose((ears - ankles)[[0, 2]], 0, atol=1e-6)  # feet -> ears now points straight up


def test_filter_smooths_jitter_and_can_reset():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    rng = np.random.default_rng(1)
    noisy = [np.array([1.0]) + rng.normal(0, 0.05, 1) for _ in range(60)]
    out = [f(v, i / 30) for i, v in enumerate(noisy)]
    assert np.std(out[20:]) < np.std(noisy[20:]) / 2
    f.reset()
    assert f(np.array([5.0]), 10.0)[0] == 5.0  # after reset, first value passes straight through


def test_tracker_table_matches_vrchat_slots():
    assert [t.osc_address[-1] for t in lm.TRACKERS.values()] == list("12345678")
    assert set(compute_trackers(standing_person_unity())) == set(lm.TRACKERS) | {"head"}
