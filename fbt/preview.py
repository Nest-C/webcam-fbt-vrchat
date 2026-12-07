"""The camera preview window: skeleton overlay, status text and key presses."""

import cv2

from .landmarks import SKELETON_LINES

WINDOW_TITLE = "Webcam FBT for VRChat"
HELP_TEXT = "C calibrate | SPACE pause | M mirror | R rotate | S cam settings | Q quit"
DRAW_IF_VISIBILITY_ABOVE = 0.3

GREEN = (0, 255, 0)
ORANGE = (0, 200, 255)
STATUS_OK = (0, 200, 0)
STATUS_BAD = (0, 0, 255)
WHITE = (255, 255, 255)

# Keys -> action names handled by the app.
KEY_ACTIONS = {
    ord("q"): "quit", 27: "quit",  # 27 = Esc
    ord(" "): "toggle_sending",
    ord("m"): "toggle_mirror",
    ord("c"): "calibrate",
    ord("r"): "rotate",
    ord("s"): "camera_settings",
}


def draw_skeleton(frame, pose):
    h, w = frame.shape[:2]

    def pixel(i):
        lm = pose.image_points[i]
        return int(lm.x * w), int(lm.y * h)

    visible = pose.visibility > DRAW_IF_VISIBILITY_ABOVE
    for a, b in SKELETON_LINES:
        if visible[a] and visible[b]:
            cv2.line(frame, pixel(a), pixel(b), GREEN, 2)
    for i in range(len(pose.image_points)):
        if visible[i]:
            cv2.circle(frame, pixel(i), 3, ORANGE, -1)


def show(frame, status, fps, scale, mirror):
    """Draw the status bar, show the window and return the action for any key pressed (or None)."""
    view = cv2.flip(frame, 1) if mirror else frame
    color = STATUS_OK if status == "SENDING" else STATUS_BAD
    cv2.putText(view, f"{status}  {fps:.0f} FPS  scale {scale:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(view, HELP_TEXT, (10, view.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
    cv2.imshow(WINDOW_TITLE, view)
    return KEY_ACTIONS.get(cv2.waitKey(1) & 0xFF)


def close():
    cv2.destroyAllWindows()
