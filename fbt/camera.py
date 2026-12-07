"""Webcam capture on a background thread, so we always work on the newest frame."""

import sys
import threading
import time

import cv2

ROTATIONS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def rotate_frame(frame, degrees):
    code = ROTATIONS.get(degrees)
    return frame if code is None else cv2.rotate(frame, code)


class Camera:
    def __init__(self, index, width, height):
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(index, backend)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, 60)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}. Try --camera 1")

        self._reset_zoom()
        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Camera {index} opened at {actual_w}x{actual_h}")

        self._frame = None
        self._timestamp = 0.0
        self._running = True
        self._lock = threading.Lock()
        threading.Thread(target=self._capture_loop, daemon=True).start()

    def _reset_zoom(self):
        """Undo digital zoom for the widest view. Drivers use different ranges; bad values are ignored."""
        for zoom in (0, 100):
            self._cap.set(cv2.CAP_PROP_ZOOM, zoom)

    def _capture_loop(self):
        while self._running:
            ok, frame = self._cap.read()
            if ok:
                with self._lock:
                    self._frame, self._timestamp = frame, time.time()
            else:
                time.sleep(0.01)

    def latest_frame(self):
        """Returns (frame, capture time in seconds), or (None, 0.0) before the first frame."""
        with self._lock:
            if self._frame is None:
                return None, 0.0
            return self._frame.copy(), self._timestamp

    def open_settings(self):
        """Show the driver's own settings window (Windows): zoom, field of view, exposure..."""
        self._cap.set(cv2.CAP_PROP_SETTINGS, 1)

    def release(self):
        self._running = False
        time.sleep(0.05)
        self._cap.release()
