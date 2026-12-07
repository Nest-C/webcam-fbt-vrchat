"""
Webcam Full Body Tracking for VRChat.

How the pieces fit together (one frame, top to bottom):

    camera.py         grab the newest webcam frame
    pose_detector.py  MediaPipe finds 33 body landmarks in it
    pose_math.py      convert to VRChat's coordinate system, smooth the jitter
    body.py           turn landmarks into tracker positions + rotations
    vrchat_osc.py     send them to VRChat over OSC
    preview.py        draw the skeleton window and read key presses

    app.py            the main loop that runs the steps above
    config.py         settings file + command line options
    landmarks.py      landmark numbers and the list of trackers
"""
