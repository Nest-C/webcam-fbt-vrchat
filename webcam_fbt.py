"""
Webcam Full Body Tracking for VRChat
====================================

Estimates your body pose from a normal webcam with Google MediaPipe and sends it
to VRChat as up to 8 virtual trackers using VRChat's built-in OSC tracker input.

Tracker slots sent to VRChat:
    1 = hip          2 = left foot     3 = right foot
    4 = left knee    5 = right knee    6 = chest
    7 = left elbow   8 = right elbow
plus  /tracking/trackers/head/*  (used by VRChat only to line the trackers up
with your headset).

Keys in the preview window:
    C      calibrate height (stand straight, whole body in view)
    SPACE  pause / resume sending to VRChat
    M      mirror the preview image
    R      rotate the camera image 90 deg (for a camera mounted sideways)
    S      open the webcam's own settings (set Zoom to minimum here)
    Q/ESC  quit
"""

import argparse
import json
import math
import os
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np
from pythonosc.udp_client import SimpleUDPClient

try:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision
except ImportError:  # pragma: no cover
    print("MediaPipe is missing. Run:  pip install -r requirements.txt")
    sys.exit(1)

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "fbt_config.json")

MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}

# MediaPipe pose landmark indices ("left" = the person's own left)
NOSE = 0
L_EAR, R_EAR = 7, 8
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_HEEL, R_HEEL = 29, 30
L_TOE, R_TOE = 31, 32

SKELETON_LINES = [
    (L_SHOULDER, R_SHOULDER), (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST), (L_SHOULDER, L_HIP),
    (R_SHOULDER, R_HIP), (L_HIP, R_HIP), (L_HIP, L_KNEE), (L_KNEE, L_ANKLE),
    (R_HIP, R_KNEE), (R_KNEE, R_ANKLE), (L_ANKLE, L_HEEL), (L_HEEL, L_TOE),
    (L_ANKLE, L_TOE), (R_ANKLE, R_HEEL), (R_HEEL, R_TOE), (R_ANKLE, R_TOE),
]

# name -> (VRChat slot, landmarks that must be visible)
TRACKERS = {
    "hip":    (1, [L_HIP, R_HIP, L_SHOULDER, R_SHOULDER]),
    "lfoot":  (2, [L_ANKLE, L_HEEL, L_TOE, L_KNEE]),
    "rfoot":  (3, [R_ANKLE, R_HEEL, R_TOE, R_KNEE]),
    "lknee":  (4, [L_KNEE, L_HIP]),
    "rknee":  (5, [R_KNEE, R_HIP]),
    "chest":  (6, [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]),
    "lelbow": (7, [L_ELBOW, L_SHOULDER]),
    "relbow": (8, [R_ELBOW, R_SHOULDER]),
}

DEFAULT_CONFIG = {
    "camera": 0,
    "width": 1280,
    "height": 720,
    "model": "full",
    "osc_ip": "127.0.0.1",
    "osc_port": 9000,
    "trackers": ["hip", "lfoot", "rfoot"],
    "send_head": True,
    "user_height_m": 1.70,
    "scale": 1.0,
    "smoothing_min_cutoff": 1.0,
    "smoothing_beta": 0.3,
    "min_visibility": 0.5,
    "mirror_preview": True,
    "rotate": 0,
    "tilt_matrix": None,
}


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg.update(json.load(f))
        except Exception as e:
            print(f"[warn] could not read {CONFIG_PATH}: {e}")
    return cfg


def save_config(cfg):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def ensure_model(kind):
    path = os.path.join(HERE, f"pose_landmarker_{kind}.task")
    if not os.path.exists(path):
        print(f"Downloading MediaPipe '{kind}' pose model (one time only)...")
        urllib.request.urlretrieve(MODEL_URLS[kind], path)
        print("  done.")
    return path


class OneEuroFilter:
    """Vectorised One-Euro filter: little jitter when still, little lag when moving."""

    def __init__(self, min_cutoff=1.0, beta=0.3, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x_prev is None:
            self.x_prev, self.dx_prev, self.t_prev = x.copy(), np.zeros_like(x), t
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


def _norm(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else v


def basis_from_right_up(right, up):
    """Orthonormal Unity-style basis (columns = right, up, forward)."""
    u = _norm(up)
    r = _norm(right - np.dot(right, u) * u)
    f = np.cross(r, u)  # Unity (left-handed): right x up = forward
    return np.column_stack([r, u, f])


def basis_from_forward_up(forward, up):
    f = _norm(forward)
    u = _norm(up - np.dot(up, f) * f)
    r = np.cross(u, f)  # up x forward = right
    return np.column_stack([r, u, f])


def matrix_to_unity_euler(m):
    """Rotation matrix -> Unity Euler degrees (applied Z, then X, then Y)."""
    x = math.asin(max(-1.0, min(1.0, -m[1, 2])))
    if abs(m[1, 2]) < 0.9999:
        y = math.atan2(m[0, 2], m[2, 2])
        z = math.atan2(m[1, 0], m[1, 1])
    else:  # gimbal lock
        y = math.atan2(-m[2, 0], m[0, 0])
        z = 0.0
    return [math.degrees(x), math.degrees(y), math.degrees(z)]


def to_unity(world_landmarks):
    """
    MediaPipe world coords (metres, hip-centred, x = image right, y = down,
    z = away from camera) -> Unity coords for a player facing the camera
    (x = player's right, y = up, z = player's forward / towards the camera).
    """
    p = np.array([[l.x, l.y, l.z] for l in world_landmarks], dtype=np.float64)
    return -p


def mid(p, a, b):
    return (p[a] + p[b]) * 0.5


# --------------------------------------------------------------------------- #
#  Pose -> trackers
# --------------------------------------------------------------------------- #
def compute_trackers(p):
    """p: (33,3) Unity-space landmarks, already scaled. Returns name -> (pos, rot)."""
    out = {}
    hip_c = mid(p, L_HIP, R_HIP)
    sh_c = mid(p, L_SHOULDER, R_SHOULDER)
    body_up = sh_c - hip_c
    hip_right = p[R_HIP] - p[L_HIP]
    sh_right = p[R_SHOULDER] - p[L_SHOULDER]

    out["hip"] = (hip_c, basis_from_right_up(hip_right, body_up))
    # chest tracker sits about 1/3 of the way down from the shoulders
    out["chest"] = (sh_c + (hip_c - sh_c) * 0.3, basis_from_right_up(sh_right, body_up))

    for side, ankle, heel, toe, knee, hip in (
        ("l", L_ANKLE, L_HEEL, L_TOE, L_KNEE, L_HIP),
        ("r", R_ANKLE, R_HEEL, R_TOE, R_KNEE, R_HIP),
    ):
        out[side + "foot"] = (p[ankle], basis_from_forward_up(p[toe] - p[heel], p[knee] - p[ankle]))
        # knee tracker: slightly in front of the knee joint, oriented along the thigh
        thigh_rot = basis_from_right_up(hip_right, p[hip] - p[knee])
        out[side + "knee"] = (p[knee], thigh_rot)

    for side, sh, el in (("l", L_SHOULDER, L_ELBOW), ("r", R_SHOULDER, R_ELBOW)):
        out[side + "elbow"] = (p[el], basis_from_right_up(sh_right, p[sh] - p[el]))

    ear_c = mid(p, L_EAR, R_EAR)
    head_rot = basis_from_right_up(p[R_EAR] - p[L_EAR], ear_c - sh_c)
    # VRChat aligns to the head *bone root* (base of the skull), a bit below the ears
    head_pos = ear_c - _norm(ear_c - sh_c) * 0.04
    out["head"] = (head_pos, head_rot)
    return out


def tilt_correction(p):
    """Rotation that makes the measured body 'up' (feet -> ears) point straight up.
    Lets the camera be mounted high in a corner and tilted down."""
    a = _norm(mid(p, L_EAR, R_EAR) - mid(p, L_ANKLE, R_ANKLE))
    b = np.array([0.0, 1.0, 0.0])
    v, c = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-6:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def measure_height(p):
    """Rough standing height in metres from Unity-space landmarks (unscaled)."""
    ear_y = mid(p, L_EAR, R_EAR)[1]
    heel_y = min(p[L_HEEL][1], p[R_HEEL][1])
    return (ear_y - heel_y) + 0.13  # ear -> top of head ~13 cm


# --------------------------------------------------------------------------- #
#  Camera thread (always hands out the newest frame -> low latency)
# --------------------------------------------------------------------------- #
class Camera:
    def __init__(self, index, width, height):
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 60)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}. Try --camera 1")
        # Undo any digital zoom so we get the widest view the lens allows.
        # (Drivers use different ranges; values outside the range are just ignored.)
        for z in (0, 100):
            self.cap.set(cv2.CAP_PROP_ZOOM, z)
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Camera {index} opened at {w}x{h}")
        self.frame, self.stamp, self.running = None, 0.0, True
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.stamp = f, time.time()
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return (None, 0.0) if self.frame is None else (self.frame.copy(), self.stamp)

    def open_settings(self):
        # Shows the driver's own settings window on Windows (zoom, field of view, exposure ...)
        self.cap.set(cv2.CAP_PROP_SETTINGS, 1)

    def release(self):
        self.running = False
        time.sleep(0.05)
        self.cap.release()


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def parse_args(cfg):
    ap = argparse.ArgumentParser(description="Webcam full body tracking for VRChat (OSC)")
    ap.add_argument("--camera", type=int, default=cfg["camera"], help="webcam index (0, 1, 2 ...)")
    ap.add_argument("--width", type=int, default=cfg["width"])
    ap.add_argument("--height", type=int, default=cfg["height"])
    ap.add_argument("--model", choices=MODEL_URLS.keys(), default=cfg["model"],
                    help="lite = fastest, full = balanced, heavy = most accurate")
    ap.add_argument("--ip", default=cfg["osc_ip"], help="VRChat PC / Quest IP (127.0.0.1 = this PC)")
    ap.add_argument("--port", type=int, default=cfg["osc_port"])
    ap.add_argument("--trackers", default=",".join(cfg["trackers"]),
                    help="comma list from: " + ",".join(TRACKERS) + "  (or 'all')")
    ap.add_argument("--user-height", type=float, default=cfg["user_height_m"],
                    help="your real height in metres, used by calibration (C key)")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=cfg["rotate"],
                    help="rotate the camera image; use 90 or 270 for a camera mounted sideways")
    ap.add_argument("--no-head", action="store_true", help="don't send head alignment")
    ap.add_argument("--no-preview", action="store_true", help="run without the camera window")
    return ap.parse_args()


def main():
    cfg = load_config()
    args = parse_args(cfg)
    active = list(TRACKERS) if args.trackers.strip() == "all" else [
        t.strip() for t in args.trackers.split(",") if t.strip() in TRACKERS]
    send_head = cfg["send_head"] and not args.no_head
    cfg.update(camera=args.camera, width=args.width, height=args.height, model=args.model,
               osc_ip=args.ip, osc_port=args.port, trackers=active, user_height_m=args.user_height,
               rotate=args.rotate)

    landmarker = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=ensure_model(args.model)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    ))
    osc = SimpleUDPClient(args.ip, args.port)
    cam = Camera(args.camera, args.width, args.height)
    filt = OneEuroFilter(cfg["smoothing_min_cutoff"], cfg["smoothing_beta"])

    print(f"Sending trackers {active} (+head={send_head}) to {args.ip}:{args.port}")
    print("Keys: C = calibrate | SPACE = pause | M = mirror | R = rotate | S = camera settings | Q = quit")

    sending, mirror = True, cfg["mirror_preview"]
    last_good = {}
    last_ts_ms, fps, fps_t, fps_n = 0, 0.0, time.time(), 0
    calibrate_request = False
    announced = False
    print("Waiting for your whole body to appear in the camera...")

    try:
        while True:
            frame, stamp = cam.read()
            if frame is None:
                time.sleep(0.005)
                continue

            rot_code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                        270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(cfg["rotate"])
            if rot_code is not None:
                frame = cv2.rotate(frame, rot_code)

            ts_ms = max(int(stamp * 1000), last_ts_ms + 1)
            last_ts_ms = ts_ms
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)

            status = "NO BODY DETECTED"
            if res.pose_world_landmarks:
                img_lm = res.pose_landmarks[0]
                vis = np.array([getattr(l, "visibility", 1.0) or 0.0 for l in img_lm])
                raw = to_unity(res.pose_world_landmarks[0])
                if cfg["tilt_matrix"] is not None:
                    raw = raw @ np.array(cfg["tilt_matrix"]).T
                p = filt(raw, stamp)

                if calibrate_request:
                    needed = [L_EAR, R_EAR, L_HEEL, R_HEEL]
                    if vis[needed].min() > cfg["min_visibility"]:
                        untilted = to_unity(res.pose_world_landmarks[0])
                        tilt = tilt_correction(untilted)
                        cfg["tilt_matrix"] = tilt.round(5).tolist()
                        raw = untilted @ tilt.T
                        filt.x_prev = None  # restart smoothing in the new frame
                        angle = math.degrees(math.acos(max(-1.0, min(1.0, tilt[1, 1]))))
                        print(f"Camera tilt corrected: {angle:.0f} deg")
                        measured = measure_height(raw)
                        cfg["scale"] = round(args.user_height / measured, 4)
                        save_config(cfg)
                        print(f"Calibrated: measured {measured:.2f} m -> scale {cfg['scale']}")
                    else:
                        print("Calibration failed: make sure your head and feet are in view.")
                    calibrate_request = False

                trackers = compute_trackers(p * cfg["scale"])

                for name in active + (["head"] if send_head else []):
                    if name == "head":
                        need = [L_EAR, R_EAR, L_SHOULDER, R_SHOULDER]
                        addr = "/tracking/trackers/head"
                    else:
                        slot, need = TRACKERS[name]
                        addr = f"/tracking/trackers/{slot}"
                    if vis[need].min() >= cfg["min_visibility"]:
                        pos, rot = trackers[name]
                        last_good[name] = ([float(v) for v in pos], matrix_to_unity_euler(rot))
                    if sending and name in last_good:  # hold last good pose when occluded
                        pos, eul = last_good[name]
                        osc.send_message(addr + "/position", pos)
                        osc.send_message(addr + "/rotation", eul)
                        if not announced:
                            print("Body found - tracker data is now being sent to VRChat.")
                            announced = True

                status = "SENDING" if sending else "PAUSED"
                if not args.no_preview:
                    h, w = frame.shape[:2]
                    for a, b in SKELETON_LINES:
                        if vis[a] > 0.3 and vis[b] > 0.3:
                            cv2.line(frame, (int(img_lm[a].x * w), int(img_lm[a].y * h)),
                                     (int(img_lm[b].x * w), int(img_lm[b].y * h)), (0, 255, 0), 2)
                    for i, l in enumerate(img_lm):
                        if vis[i] > 0.3:
                            cv2.circle(frame, (int(l.x * w), int(l.y * h)), 3, (0, 200, 255), -1)

            fps_n += 1
            if time.time() - fps_t >= 1.0:
                fps, fps_n, fps_t = fps_n / (time.time() - fps_t), 0, time.time()

            if not args.no_preview:
                view = cv2.flip(frame, 1) if mirror else frame
                color = (0, 200, 0) if status == "SENDING" else (0, 0, 255)
                cv2.putText(view, f"{status}  {fps:.0f} FPS  scale {cfg['scale']:.2f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.putText(view, "C calibrate | SPACE pause | M mirror | R rotate | S cam settings | Q quit", (10, view.shape[0] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.imshow("Webcam FBT for VRChat", view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord(" "):
                    sending = not sending
                elif key == ord("m"):
                    mirror = not mirror
                elif key == ord("c"):
                    calibrate_request = True
                elif key == ord("r"):
                    cfg["rotate"] = (cfg["rotate"] + 90) % 360
                    filt.x_prev = None
                    print(f"Camera rotation: {cfg['rotate']} deg")
                elif key == ord("s"):
                    cam.open_settings()
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        landmarker.close()
        cv2.destroyAllWindows()
        save_config(cfg)


if __name__ == "__main__":
    main()
