"""Webcam -> MediaPipe HandLandmarker -> normalized 63-dim feature vector."""
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from gesture_control.config import load_config

HAND_CONNECTIONS = [(c.start, c.end)
                    for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]
WRIST, MIDDLE_MCP = 0, 9
SWAP = {"Left": "Right", "Right": "Left"}                  # FIX


class HandTracker:
    def __init__(self, cfg):
        lm = cfg["landmarker"]
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(cfg["paths"]["landmarker_model"])),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=lm["num_hands"],
            min_hand_detection_confidence=lm["min_detection_confidence"],
            min_hand_presence_confidence=lm["min_presence_confidence"],
            min_tracking_confidence=lm["min_tracking_confidence"],
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.mirror = cfg["camera"]["mirror"]                  # FIX
        self._t0 = time.perf_counter()
        self._last_ts = -1

    def detect_all(self, frame_bgr):
        """All hands: list of (points (21,3), 'Left'/'Right'). Empty list if none."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.perf_counter() - self._t0) * 1000)
        ts = max(ts, self._last_ts + 1)          # VIDEO mode needs increasing ms
        self._last_ts = ts
        result = self.landmarker.detect_for_video(image, ts)
        hands = []
        for lms, handed in zip(result.hand_landmarks, result.handedness):
            pts = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
            side = handed[0].category_name
            if self.mirror:                                    # FIX: flipped frame
                side = SWAP[side]                              #      flips the label
            hands.append((pts, side))
        return hands

    def detect(self, frame_bgr):
        """First hand only (used by the models later). (pts, side) or (None, None)."""
        hands = self.detect_all(frame_bgr)
        return hands[0] if hands else (None, None)

    def close(self):
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def normalize(pts, side):
    """(21,3) -> (63,) independent of hand position, size and left/right."""
    p = pts - pts[WRIST]                         # 1. wrist becomes the origin
    scale = np.linalg.norm(p[MIDDLE_MCP, :2])    # 2. palm length becomes 1
    p = p / max(scale, 1e-6)
    if side == "Left":                           # 3. mirror left hand onto right
        p[:, 0] *= -1
    return p.reshape(-1).astype(np.float32)


def open_camera(cfg):
    cam = cfg["camera"]
    cap = cv2.VideoCapture(cam["index"], cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam["height"])
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {cam['index']}")
    return cap


def read_frame(cap, cfg):
    ok, frame = cap.read()
    if not ok:
        return None
    return cv2.flip(frame, 1) if cfg["camera"]["mirror"] else frame


def draw(frame, pts):
    h, w = frame.shape[:2]
    xy = (pts[:, :2] * [w, h]).astype(int)
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, tuple(map(int, xy[a])), tuple(map(int, xy[b])), (0, 255, 0), 2)
    for x, y in xy:
        cv2.circle(frame, (int(x), int(y)), 4, (0, 0, 255), -1)


def main():
    cfg = load_config()
    cap = open_camera(cfg)
    fps, prev = 0.0, time.perf_counter()
    with HandTracker(cfg) as tracker:
        while True:
            frame = read_frame(cap, cfg)
            if frame is None:
                break

            hands = tracker.detect_all(frame)
            for i, (pts, side) in enumerate(hands):
                draw(frame, pts)
                feat = normalize(pts, side)
                text = (f"{side}  tip8=({feat[24]:+.2f},{feat[25]:+.2f})"
                        f"  wrist=({pts[0,0]:.2f},{pts[0,1]:.2f})")
                cv2.putText(frame, text, (10, 60 + 30 * i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
            prev = now
            cv2.putText(frame, f"FPS {fps:.0f}  hands={len(hands)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow("landmarks (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
