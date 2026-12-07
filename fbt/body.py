"""Body geometry: where each tracker goes, plus height and tilt calibration.

All functions take `points`: a (33, 3) array of landmarks in Unity coordinates
(see pose_math.py), in metres.
"""

import math

import numpy as np

from .landmarks import (
    LEFT_ANKLE, LEFT_EAR, LEFT_ELBOW, LEFT_HEEL, LEFT_HIP, LEFT_KNEE, LEFT_SHOULDER, LEFT_TOE,
    RIGHT_ANKLE, RIGHT_EAR, RIGHT_ELBOW, RIGHT_HEEL, RIGHT_HIP, RIGHT_KNEE, RIGHT_SHOULDER, RIGHT_TOE,
)
from .pose_math import (
    midpoint, normalize, rotation_between, rotation_from_forward_up, rotation_from_right_up,
)

# How far down from the shoulders the chest tracker sits (0 = shoulders, 1 = hips).
CHEST_POSITION_ALONG_SPINE = 0.3

# VRChat lines up with the head bone's root (base of the skull), a bit below the ears.
HEAD_ROOT_BELOW_EARS_M = 0.04

# Typical distance from the ears to the top of the head.
EARS_TO_TOP_OF_HEAD_M = 0.13

UP = np.array([0.0, 1.0, 0.0])


def compute_trackers(points):
    """Return {tracker name: (position, rotation matrix)} for every tracker and the head."""
    hip_center = midpoint(points, LEFT_HIP, RIGHT_HIP)
    shoulder_center = midpoint(points, LEFT_SHOULDER, RIGHT_SHOULDER)
    spine_up = shoulder_center - hip_center
    hips_right = points[RIGHT_HIP] - points[LEFT_HIP]
    shoulders_right = points[RIGHT_SHOULDER] - points[LEFT_SHOULDER]

    trackers = {
        "hip": (hip_center, rotation_from_right_up(hips_right, spine_up)),
        "chest": (
            shoulder_center + (hip_center - shoulder_center) * CHEST_POSITION_ALONG_SPINE,
            rotation_from_right_up(shoulders_right, spine_up),
        ),
    }

    legs = {
        "l": (LEFT_ANKLE, LEFT_HEEL, LEFT_TOE, LEFT_KNEE, LEFT_HIP),
        "r": (RIGHT_ANKLE, RIGHT_HEEL, RIGHT_TOE, RIGHT_KNEE, RIGHT_HIP),
    }
    for side, (ankle, heel, toe, knee, hip) in legs.items():
        foot_forward = points[toe] - points[heel]
        shin_up = points[knee] - points[ankle]
        thigh_up = points[hip] - points[knee]
        trackers[side + "foot"] = (points[ankle], rotation_from_forward_up(foot_forward, shin_up))
        trackers[side + "knee"] = (points[knee], rotation_from_right_up(hips_right, thigh_up))

    arms = {"l": (LEFT_SHOULDER, LEFT_ELBOW), "r": (RIGHT_SHOULDER, RIGHT_ELBOW)}
    for side, (shoulder, elbow) in arms.items():
        upper_arm_up = points[shoulder] - points[elbow]
        trackers[side + "elbow"] = (points[elbow], rotation_from_right_up(shoulders_right, upper_arm_up))

    ear_center = midpoint(points, LEFT_EAR, RIGHT_EAR)
    neck_up = ear_center - shoulder_center
    trackers["head"] = (
        ear_center - normalize(neck_up) * HEAD_ROOT_BELOW_EARS_M,
        rotation_from_right_up(points[RIGHT_EAR] - points[LEFT_EAR], neck_up),
    )
    return trackers


def measure_height(points):
    """Rough standing height in metres (feet to top of head)."""
    ears_y = midpoint(points, LEFT_EAR, RIGHT_EAR)[1]
    lowest_heel_y = min(points[LEFT_HEEL][1], points[RIGHT_HEEL][1])
    return (ears_y - lowest_heel_y) + EARS_TO_TOP_OF_HEAD_M


def tilt_correction(points):
    """Rotation that makes a standing body point straight up.

    Lets the camera sit high in a corner, tilted down: we measure which way
    'feet -> ears' points and rotate that onto true up.
    """
    body_up = midpoint(points, LEFT_EAR, RIGHT_EAR) - midpoint(points, LEFT_ANKLE, RIGHT_ANKLE)
    return rotation_between(body_up, UP)


def calibrate(points_untilted, real_height_m):
    """Work out camera tilt and body scale from one frame of the user standing straight.

    Returns (tilt matrix, scale factor, tilt angle in degrees, measured height in metres).
    """
    tilt = tilt_correction(points_untilted)
    measured = measure_height(points_untilted @ tilt.T)
    scale = real_height_m / measured
    angle = math.degrees(math.acos(max(-1.0, min(1.0, tilt[1, 1]))))
    return tilt, scale, angle, measured
