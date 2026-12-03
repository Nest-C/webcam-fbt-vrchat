"""
Connection test: sends a fixed standing pose to VRChat for 30 seconds,
without using the webcam. If VRChat's OSC Debug panel starts showing
/tracking/trackers/... messages, the connection works.

Usage:  test_osc.bat            (same PC)
        test_osc.bat 192.168.1.50   (Quest standalone: your Quest's IP)
"""
import sys
import time

from pythonosc.udp_client import SimpleUDPClient

ip = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
port = int(sys.argv[2]) if len(sys.argv) > 2 else 9000
osc = SimpleUDPClient(ip, port)

pose = {
    "head": (0.0, 1.55, 0.0),
    "1": (0.0, 0.95, 0.0),     # hip
    "2": (-0.1, 0.08, 0.0),    # left foot
    "3": (0.1, 0.08, 0.0),     # right foot
}

print(f"Sending test pose to {ip}:{port} for 30 seconds...")
print("Look at VRChat's OSC Debug panel now.")
end = time.time() + 30
n = 0
while time.time() < end:
    for slot, pos in pose.items():
        osc.send_message(f"/tracking/trackers/{slot}/position", list(pos))
        osc.send_message(f"/tracking/trackers/{slot}/rotation", [0.0, 0.0, 0.0])
    n += 1
    if n % 30 == 0:
        print(f"  sent {n} frames")
    time.sleep(1 / 30)
print("Done.")
