from collections import deque
import logging

logger = logging.getLogger(__name__)

class TrackBuffer:
    """Maintains a circular buffer of recent (frame, emotion, action) for each track."""

    def __init__(self, maxlen=60):
        self.maxlen = maxlen
        self.buffers = {}          # track_id -> deque of (frame, emotion, action)

    def add(self, track_id, frame, emotion=None, action=None):
        """Add a frame's data for a track."""
        if track_id not in self.buffers:
            self.buffers[track_id] = deque(maxlen=self.maxlen)
        self.buffers[track_id].append((frame, emotion, action))

    def get(self, track_id):
        """Return the buffer for a track, or None."""
        return self.buffers.get(track_id)

    def clear(self, track_id):
        """Remove buffer for a track (e.g., when track disappears)."""
        if track_id in self.buffers:
            del self.buffers[track_id]

    def all_tracks(self):
        return list(self.buffers.keys())