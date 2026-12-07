"""The main loop: camera -> pose -> trackers -> VRChat, once per frame."""

import time

import numpy as np

from . import preview
from .body import calibrate, compute_trackers
from .camera import Camera, rotate_frame
from .config import apply_command_line, load_config, save_config
from .landmarks import CALIBRATION_NEEDS_VISIBLE, HEAD, TRACKERS
from .pose_detector import PoseDetector
from .pose_math import OneEuroFilter
from .vrchat_osc import VRChatSender


class FpsCounter:
    def __init__(self):
        self.fps = 0.0
        self._frames = 0
        self._since = time.time()

    def tick(self):
        self._frames += 1
        elapsed = time.time() - self._since
        if elapsed >= 1.0:
            self.fps = self._frames / elapsed
            self._frames, self._since = 0, time.time()


class TrackingApp:
    def __init__(self, config, send_head, show_preview):
        self.config = config
        self.show_preview = show_preview
        self.trackers = [TRACKERS[name] for name in config["trackers"]]
        if send_head:
            self.trackers.append(HEAD)

        self.detector = PoseDetector(config["model"])
        self.sender = VRChatSender(config["osc_ip"], config["osc_port"])
        self.camera = Camera(config["camera"], config["width"], config["height"])
        self.smoother = OneEuroFilter(config["smoothing_min_cutoff"], config["smoothing_beta"])
        self.fps = FpsCounter()

        self.sending = True
        self.mirror = config["mirror_preview"]
        self.calibration_requested = False
        self.running = True

    # --- main loop --------------------------------------------------------
    def run(self):
        names = [t.name for t in self.trackers]
        print(f"Sending {names} to {self.config['osc_ip']}:{self.config['osc_port']}")
        print("Keys: C = calibrate | SPACE = pause | M = mirror | R = rotate | S = camera settings | Q = quit")
        print("Waiting for your whole body to appear in the camera...")
        try:
            while self.running:
                self.process_one_frame()
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def process_one_frame(self):
        frame, timestamp = self.camera.latest_frame()
        if frame is None:
            time.sleep(0.005)
            return
        frame = rotate_frame(frame, self.config["rotate"])

        pose = self.detector.detect(frame, timestamp)
        if pose is None:
            status = "NO BODY DETECTED"
        else:
            if self.calibration_requested:
                self.calibrate(pose)
            self.send_trackers(pose, timestamp)
            status = "SENDING" if self.sending else "PAUSED"
            if self.show_preview:
                preview.draw_skeleton(frame, pose)

        self.fps.tick()
        if self.show_preview:
            action = preview.show(frame, status, self.fps.fps, self.config["scale"], self.mirror)
            self.handle_action(action)

    # --- steps ------------------------------------------------------------
    def send_trackers(self, pose, timestamp):
        points = self.straighten(pose.world_points)
        points = self.smoother(points, timestamp) * self.config["scale"]
        poses = compute_trackers(points)

        for tracker in self.trackers:
            position, rotation = poses[tracker.name]
            trusted = pose.visibility[list(tracker.needs_visible)].min() >= self.config["min_visibility"]
            self.sender.update(tracker, position, rotation, trusted)
            if self.sending:
                first_time = not self.sender.has_sent_anything
                if self.sender.send(tracker) and first_time:
                    print("Body found - tracker data is now being sent to VRChat.")

    def straighten(self, points):
        """Undo the camera tilt measured during calibration (if any)."""
        tilt = self.config["tilt_matrix"]
        return points if tilt is None else points @ np.array(tilt).T

    def calibrate(self, pose):
        self.calibration_requested = False
        head_and_feet = list(CALIBRATION_NEEDS_VISIBLE)
        if pose.visibility[head_and_feet].min() <= self.config["min_visibility"]:
            print("Calibration failed: make sure your head and feet are in view.")
            return

        tilt, scale, angle, measured = calibrate(pose.world_points, self.config["user_height_m"])
        self.config["tilt_matrix"] = tilt.round(5).tolist()
        self.config["scale"] = round(scale, 4)
        self.smoother.reset()  # old smoothed values were in the old, tilted frame
        save_config(self.config)
        print(f"Camera tilt corrected: {angle:.0f} deg")
        print(f"Calibrated: measured {measured:.2f} m -> scale {self.config['scale']}")

    def handle_action(self, action):
        if action == "quit":
            self.running = False
        elif action == "toggle_sending":
            self.sending = not self.sending
        elif action == "toggle_mirror":
            self.mirror = not self.mirror
        elif action == "calibrate":
            self.calibration_requested = True
        elif action == "rotate":
            self.config["rotate"] = (self.config["rotate"] + 90) % 360
            self.smoother.reset()
            print(f"Camera rotation: {self.config['rotate']} deg")
        elif action == "camera_settings":
            self.camera.open_settings()

    def shutdown(self):
        self.camera.release()
        self.detector.close()
        preview.close()
        save_config(self.config)


def main(argv=None):
    config, options = apply_command_line(load_config(), argv)
    TrackingApp(config, options.send_head, options.show_preview).run()
