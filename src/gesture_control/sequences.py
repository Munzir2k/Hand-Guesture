"""Turn per-frame hand data into the fixed-length sequences the swipe model reads."""
from collections import deque
import numpy as np

MOTION_SCALE = 5.0   # makes wrist motion (~0.3 of frame) similar in size to shape features (~1)


def sequence_features(feats, wrists):
    """feats: (T,63) normalized hand shape per frame.  wrists: (T,2) raw wrist x,y in 0..1.
    Returns (T,65): hand shape + wrist path relative to the first frame."""
    feats = np.asarray(feats, dtype=np.float32)
    wrists = np.asarray(wrists, dtype=np.float32)
    motion = (wrists - wrists[0]) * MOTION_SCALE
    return np.concatenate([feats, motion], axis=1).astype(np.float32)


class SequenceBuffer:
    """Rolling window of the last `seq_len` frames."""

    def __init__(self, seq_len):
        self.seq_len = seq_len
        self.feats = deque(maxlen=seq_len)
        self.wrists = deque(maxlen=seq_len)

    def add(self, feat, wrist):
        self.feats.append(feat)
        self.wrists.append(wrist)

    def clear(self):
        self.feats.clear()
        self.wrists.clear()

    def full(self):
        return len(self.feats) == self.seq_len

    def features(self):
        return sequence_features(self.feats, self.wrists)

    def travel(self):
        """Size of the wrist's path in this window (fraction of the frame). Used in Part 8."""
        if len(self.wrists) < 2:
            return 0.0
        w = np.asarray(self.wrists)
        return float(np.linalg.norm(w.max(axis=0) - w.min(axis=0)))
