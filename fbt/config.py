"""Settings: the saved fbt_config.json file plus command line options."""

import argparse
import json
import os

from .landmarks import TRACKERS
from .pose_detector import MODEL_URLS

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(PROJECT_DIR, "fbt_config.json")

DEFAULT_CONFIG = {
    # camera
    "camera": 0,
    "width": 1280,
    "height": 720,
    "rotate": 0,                 # 0/90/180/270, for a camera mounted sideways
    "mirror_preview": True,
    # pose model
    "model": "full",             # lite / full / heavy
    # VRChat
    "osc_ip": "127.0.0.1",
    "osc_port": 9000,
    "trackers": ["hip", "lfoot", "rfoot"],
    "send_head": True,
    # calibration (written when you press C)
    "user_height_m": 1.70,
    "scale": 1.0,
    "tilt_matrix": None,
    # tuning
    "smoothing_min_cutoff": 1.0,
    "smoothing_beta": 0.3,
    "min_visibility": 0.5,
}


def load_config():
    config = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                config.update(json.load(f))
        except Exception as e:
            print(f"[warn] could not read {CONFIG_PATH}: {e}")
    return config


def save_config(config):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def apply_command_line(config, argv=None):
    """Read command line options. Anything given overrides (and is saved into) the config.

    Returns (config, run options that are never saved).
    """
    ap = argparse.ArgumentParser(description="Webcam full body tracking for VRChat (OSC)")
    ap.add_argument("--camera", type=int, default=config["camera"], help="webcam index (0, 1, 2 ...)")
    ap.add_argument("--width", type=int, default=config["width"])
    ap.add_argument("--height", type=int, default=config["height"])
    ap.add_argument("--model", choices=MODEL_URLS.keys(), default=config["model"],
                    help="lite = fastest, full = balanced, heavy = most accurate")
    ap.add_argument("--ip", default=config["osc_ip"], help="VRChat PC / Quest IP (127.0.0.1 = this PC)")
    ap.add_argument("--port", type=int, default=config["osc_port"])
    ap.add_argument("--trackers", default=",".join(config["trackers"]),
                    help="comma list from: " + ",".join(TRACKERS) + "  (or 'all')")
    ap.add_argument("--user-height", type=float, default=config["user_height_m"],
                    help="your real height in metres, used by calibration (C key)")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=config["rotate"],
                    help="rotate the camera image; use 90 or 270 for a camera mounted sideways")
    ap.add_argument("--no-head", action="store_true", help="don't send head alignment")
    ap.add_argument("--no-preview", action="store_true", help="run without the camera window")
    args = ap.parse_args(argv)

    if args.trackers.strip() == "all":
        trackers = list(TRACKERS)
    else:
        trackers = [t.strip() for t in args.trackers.split(",") if t.strip() in TRACKERS]

    config.update(
        camera=args.camera, width=args.width, height=args.height, rotate=args.rotate,
        model=args.model, osc_ip=args.ip, osc_port=args.port, trackers=trackers,
        user_height_m=args.user_height,
    )
    run_options = argparse.Namespace(
        send_head=config["send_head"] and not args.no_head,
        show_preview=not args.no_preview,
    )
    return config, run_options
