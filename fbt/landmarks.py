"""Names for MediaPipe's 33 pose landmarks, and the trackers we build from them.

"Left" and "right" always mean the person's own left and right.
"""

from dataclasses import dataclass

# --- MediaPipe landmark numbers -------------------------------------------
NOSE = 0
LEFT_EAR, RIGHT_EAR = 7, 8
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28
LEFT_HEEL, RIGHT_HEEL = 29, 30
LEFT_TOE, RIGHT_TOE = 31, 32

# Bones drawn in the preview window.
SKELETON_LINES = [
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_SHOULDER, LEFT_ELBOW), (LEFT_ELBOW, LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW), (RIGHT_ELBOW, RIGHT_WRIST),
    (LEFT_SHOULDER, LEFT_HIP), (RIGHT_SHOULDER, RIGHT_HIP), (LEFT_HIP, RIGHT_HIP),
    (LEFT_HIP, LEFT_KNEE), (LEFT_KNEE, LEFT_ANKLE),
    (RIGHT_HIP, RIGHT_KNEE), (RIGHT_KNEE, RIGHT_ANKLE),
    (LEFT_ANKLE, LEFT_HEEL), (LEFT_HEEL, LEFT_TOE), (LEFT_ANKLE, LEFT_TOE),
    (RIGHT_ANKLE, RIGHT_HEEL), (RIGHT_HEEL, RIGHT_TOE), (RIGHT_ANKLE, RIGHT_TOE),
]


# --- Trackers sent to VRChat ----------------------------------------------
@dataclass(frozen=True)
class TrackerInfo:
    name: str             # short name used on the command line, e.g. "lfoot"
    osc_address: str      # where VRChat expects it
    needs_visible: tuple  # landmarks that must be clearly visible to trust it


def _slot(number):
    return f"/tracking/trackers/{number}"


TRACKERS = {
    t.name: t for t in [
        TrackerInfo("hip",    _slot(1), (LEFT_HIP, RIGHT_HIP, LEFT_SHOULDER, RIGHT_SHOULDER)),
        TrackerInfo("lfoot",  _slot(2), (LEFT_ANKLE, LEFT_HEEL, LEFT_TOE, LEFT_KNEE)),
        TrackerInfo("rfoot",  _slot(3), (RIGHT_ANKLE, RIGHT_HEEL, RIGHT_TOE, RIGHT_KNEE)),
        TrackerInfo("lknee",  _slot(4), (LEFT_KNEE, LEFT_HIP)),
        TrackerInfo("rknee",  _slot(5), (RIGHT_KNEE, RIGHT_HIP)),
        TrackerInfo("chest",  _slot(6), (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)),
        TrackerInfo("lelbow", _slot(7), (LEFT_ELBOW, LEFT_SHOULDER)),
        TrackerInfo("relbow", _slot(8), (RIGHT_ELBOW, RIGHT_SHOULDER)),
    ]
}

# Not a real tracker: VRChat only uses it to line our trackers up with the headset.
HEAD = TrackerInfo("head", "/tracking/trackers/head",
                   (LEFT_EAR, RIGHT_EAR, LEFT_SHOULDER, RIGHT_SHOULDER))

# Landmarks that must be visible to calibrate (head and feet).
CALIBRATION_NEEDS_VISIBLE = (LEFT_EAR, RIGHT_EAR, LEFT_HEEL, RIGHT_HEEL)
