"""Sends tracker poses to VRChat's OSC tracker input."""

from pythonosc.udp_client import SimpleUDPClient

from .pose_math import rotation_to_unity_euler


class VRChatSender:
    """Sends each tracker's position and rotation.

    If a body part is hidden this frame, the tracker keeps its last trusted
    pose instead of jumping to a bad guess.
    """

    def __init__(self, ip, port):
        self._client = SimpleUDPClient(ip, port)
        self._last_trusted = {}  # tracker name -> (position list, euler list)
        self.has_sent_anything = False

    def update(self, tracker, position, rotation, trusted):
        """Remember this pose if it can be trusted. Call once per tracker per frame."""
        if trusted:
            self._last_trusted[tracker.name] = (
                [float(v) for v in position],
                rotation_to_unity_euler(rotation),
            )

    def send(self, tracker):
        """Send the tracker's last trusted pose. Returns False if there is none yet."""
        if tracker.name not in self._last_trusted:
            return False
        position, euler = self._last_trusted[tracker.name]
        self._client.send_message(tracker.osc_address + "/position", position)
        self._client.send_message(tracker.osc_address + "/rotation", euler)
        self.has_sent_anything = True
        return True
