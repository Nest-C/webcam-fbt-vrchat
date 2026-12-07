"""
Webcam Full Body Tracking for VRChat - start here.

    python webcam_fbt.py --help

Keys in the preview window:
    C      calibrate height and camera tilt (stand straight, whole body in view)
    SPACE  pause / resume sending to VRChat
    M      mirror the preview image
    R      rotate the camera image 90 deg (for a camera mounted sideways)
    S      open the webcam's own settings (set Zoom to minimum here)
    Q/ESC  quit

The code lives in the fbt/ folder; fbt/__init__.py explains how the pieces fit.
"""

from fbt.app import main

if __name__ == "__main__":
    main()
