"""Wraps MediaPipe's pose model: image in, body landmarks out."""

import os
import sys
import urllib.request
from dataclasses import dataclass

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
except ImportError:  # pragma: no cover
    print("MediaPipe is missing. Run:  pip install -r requirements.txt")
    sys.exit(1)

from .pose_math import to_unity

_MODEL_BASE = "https://storage.googleapis.com/mediapipe-models/pose_landmarker"
MODEL_URLS = {
    kind: f"{_MODEL_BASE}/pose_landmarker_{kind}/float16/latest/pose_landmarker_{kind}.task"
    for kind in ("lite", "full", "heavy")
}
MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Pose:
    world_points: np.ndarray  # (33, 3) metres, Unity coordinates, origin between the hips
    image_points: list        # 33 landmarks with .x/.y from 0..1 across the image (for drawing)
    visibility: np.ndarray    # (33,) 0..1, how sure the model is each landmark is visible


def ensure_model(kind):
    """Download the model file on first use and return its path."""
    path = os.path.join(MODEL_DIR, f"pose_landmarker_{kind}.task")
    if not os.path.exists(path):
        print(f"Downloading MediaPipe '{kind}' pose model (one time only)...")
        urllib.request.urlretrieve(MODEL_URLS[kind], path)
        print("  done.")
    return path


class PoseDetector:
    def __init__(self, model_kind):
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model(model_kind)),
            running_mode=vision.RunningMode.VIDEO,  # uses the previous frame to track faster
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_timestamp_ms = 0

    def detect(self, frame_bgr, timestamp_s):
        """Returns a Pose, or None when no body is found."""
        # MediaPipe needs strictly increasing timestamps.
        timestamp_ms = max(int(timestamp_s * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.pose_world_landmarks:
            return None

        image_points = result.pose_landmarks[0]
        return Pose(
            world_points=to_unity(result.pose_world_landmarks[0]),
            image_points=image_points,
            visibility=np.array([getattr(lm, "visibility", 1.0) or 0.0 for lm in image_points]),
        )

    def close(self):
        self._landmarker.close()
