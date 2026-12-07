# Webcam Full Body Tracking for VRChat

Turns a normal webcam into up to 8 full-body trackers for VRChat. You don't need SteamVR trackers or SteamVR drivers. It uses Google MediaPipe for pose estimation and sends the trackers to VRChat through VRChat's built-in **OSC Trackers** input.

> Requires playing in **VR** (PC VR, or Quest via Link / Air Link / Virtual Desktop, or standalone Quest over Wi-Fi). The trackers align to your headset.

## 1. Install

Double-click **`start_windows.bat`**. On first run it:

1. **Checks your Python.** It looks for an official python.org Python 3.10–3.12, 64-bit. Other versions it finds, such as the MSYS2 Python or 3.13+, are listed and skipped.
2. **If none is found**, it lists what it will install and the license terms, then asks **"Accept and install? (Y/N)"**. Type **Y** to install Python 3.12 for your Windows user only, using winget or the python.org installer; no admin rights needed. Type **N** to install nothing.
3. **Sets up the packages.** It creates a private environment in this folder (`.venv`), installs the packages and checks that they load.

Later starts skip all of this and open straight away. If you delete `.venv`, setup runs again.

Mac/Linux: `pip install -r requirements.txt` then `python webcam_fbt.py`.

## 2. Set up the camera

- Place the webcam **1.5–3 m in front of you**, roughly at hip/chest height.
- Your **whole body, head to feet**, must be visible, including while you move.
- Use good, even lighting and wear clothes that contrast with the background (no baggy clothes).
- Clear the floor in front of the camera. Your feet are the hardest part to see.

### Small room? Ways to fit your whole body in view

Software can't widen the lens, but these help a lot. They're listed from biggest to smallest effect:

1. **Mount the camera sideways (portrait).** You're taller than you are wide, so turning the camera 90° gives roughly 1.8× more height in view. In the program, press **R** until the picture is upright, or start it with `--rotate 90`. The setting is saved.
2. **Put the camera high in a corner, tilted down.** The corner-to-corner distance is the longest one in the room. Pressing **C** while you stand straight also corrects for the camera's tilt.
3. **Turn off the webcam's zoom.** The program resets digital zoom automatically. Press **S** to open the webcam's own settings, where you can set Zoom to the minimum and turn off auto-framing (e.g. Logitech RightSight).
4. **Try a 4:3 resolution.** Many webcams crop the sensor in 16:9 modes. Try `--width 640 --height 480` or `--width 1280 --height 960` and see which shows more of the room.
5. **Use your phone as the webcam.** Most phones have an ultra-wide (0.5×) camera. Apps like Iriun Webcam or DroidCam make the phone show up as a normal webcam; choose the ultra-wide lens in the app, then pick it with `--camera 1`.
6. **Buy a clip-on wide-angle lens** (0.6× phone lenses are cheap and also fit many webcams).

## 3. Calibrate the program

1. Start it with your real height: `start_windows.bat --user-height 1.75`
2. Stand straight, facing the camera, and press **C** in the preview window.
   The scale is saved to `fbt_config.json`, so you only need to do this again if you move the camera.

## 4. Enable it in VRChat

1. Open the **Action Menu → Options → OSC → Enabled**.
2. Put on your headset and face the camera, the same direction as when you calibrated.
3. Open the **Quick Menu → Calibrate FBT**. You should see tracker balls at your hips and feet. Line up with your avatar and pull both triggers.
4. If the avatar ends up facing the wrong way, re-calibrate while you face the camera.

**Standalone Quest:** run with `--ip <your Quest's Wi-Fi IP>`. The PC and the Quest must be on the same network.

## Options

| Option | Default | What it does |
|---|---|---|
| `--trackers` | `hip,lfoot,rfoot` | Choose from `hip,lfoot,rfoot,lknee,rknee,chest,lelbow,relbow`, or `all` |
| `--model` | `full` | `lite` (fast PCs/laptops), `full`, `heavy` (most accurate, needs a strong CPU) |
| `--camera` | `0` | Webcam index. Try `1` if the wrong camera opens |
| `--ip` / `--port` | `127.0.0.1` / `9000` | Where VRChat is listening |
| `--user-height` | `1.70` | Your height in metres, used when you press C |
| `--no-head` | off | Don't send head alignment |
| `--no-preview` | off | Hide the camera window (saves a little CPU) |

Smoothing can be tuned in `fbt_config.json`:
- `smoothing_min_cutoff`: lower it to reduce jitter (adds lag).
- `smoothing_beta`: raise it to reduce lag on fast moves.

**Keys:** `C` calibrate (height + camera tilt) · `SPACE` pause/resume · `M` mirror · `R` rotate image · `S` webcam settings · `Q` quit

## Tips & limits

- Start with **hip + feet only** (the default). VRChat's IK handles fewer, good trackers better than many noisy ones. Add knees or elbows later if they look stable.
- One camera can't see depth well, so forward/back leg movement is weaker than side-to-side. Sitting, lying down and spinning around are unreliable.
- If a body part goes out of view, its tracker holds its last good position.
- Higher camera FPS means less latency. A 60 fps webcam helps a lot.

## For developers: how the code is organised

`webcam_fbt.py` is only the starting point. The code lives in `fbt/`, one job per file, in the order a frame flows through:

| File | Job |
|---|---|
| `fbt/camera.py` | Grab the newest webcam frame (background thread), rotate it |
| `fbt/pose_detector.py` | Run MediaPipe, return a `Pose` (3D points, image points, visibility) |
| `fbt/pose_math.py` | Coordinate conversion to Unity, rotations, Euler angles, jitter smoothing |
| `fbt/body.py` | Where each tracker sits on the body, height + tilt calibration |
| `fbt/vrchat_osc.py` | Send trackers to VRChat, hold the last good pose when a limb is hidden |
| `fbt/preview.py` | Skeleton window and key presses |
| `fbt/app.py` | The main loop that ties the steps together |
| `fbt/config.py` | `fbt_config.json` and command line options |
| `fbt/landmarks.py` | Landmark names and the tracker list (VRChat slots 1–8) |

Run the tests with `python -m pytest tests`. They check the math without a webcam or VRChat.
