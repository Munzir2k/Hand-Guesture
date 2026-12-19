"""Part 5: live pose recognition (no actions).   python -m gesture_control.predict"""
import time
import cv2
import numpy as np
import torch

from gesture_control.config import load_config
from gesture_control.landmarks import HandTracker, draw, normalize, open_camera, read_frame
from gesture_control.models import load_static

FONT = cv2.FONT_HERSHEY_SIMPLEX


class StaticPredictor:
    """Wraps the trained MLP: 63-dim feature -> probability per pose."""

    def __init__(self, cfg, device="cpu"):
        self.model, self.classes = load_static(cfg["paths"]["static_weights"], device)
        self.device = device

    @torch.no_grad()
    def __call__(self, feat):
        x = torch.from_numpy(feat).unsqueeze(0).to(self.device)     # (1, 63)
        return torch.softmax(self.model(x), dim=1)[0].cpu().numpy()  # (n_classes,)


def draw_bars(frame, probs, classes, x0=10, y0=110):
    """Probability bar for every class (first hand only)."""
    for i, (name, p) in enumerate(zip(classes, probs)):
        y = y0 + 24 * i
        cv2.rectangle(frame, (x0 + 100, y - 14), (x0 + 100 + int(150 * p), y), (0, 200, 0), -1)
        cv2.rectangle(frame, (x0 + 100, y - 14), (x0 + 250, y), (180, 180, 180), 1)
        cv2.putText(frame, f"{name}", (x0, y - 2), FONT, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"{p:.2f}", (x0 + 258, y - 2), FONT, 0.5, (255, 255, 255), 1)


def main():
    cfg = load_config()
    predictor = StaticPredictor(cfg)
    threshold = cfg["postprocess"]["static_conf"]
    cap = open_camera(cfg)
    fps, prev = 0.0, time.perf_counter()

    with HandTracker(cfg) as tracker:
        while True:
            frame = read_frame(cap, cfg)
            if frame is None:
                break
            h, w = frame.shape[:2]

            hands = tracker.detect_all(frame)
            infer_ms = 0.0
            for i, (pts, side) in enumerate(hands):
                draw(frame, pts)
                t0 = time.perf_counter()
                probs = predictor(normalize(pts, side))
                infer_ms = (time.perf_counter() - t0) * 1000

                k = int(np.argmax(probs))
                label, conf = predictor.classes[k], float(probs[k])
                confident = conf >= threshold
                color = (0, 255, 0) if confident else (0, 165, 255)
                text = f"{side}: {label} {conf:.2f}" + ("" if confident else " (low)")
                wx, wy = int(pts[0, 0] * w), int(pts[0, 1] * h)
                cv2.putText(frame, text, (max(wx - 80, 0), min(wy + 30, h - 10)), FONT, 0.7, color, 2)
                if i == 0:
                    draw_bars(frame, probs, predictor.classes)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
            prev = now
            cv2.putText(frame, f"FPS {fps:.0f}  model {infer_ms:.2f} ms  hands={len(hands)}",
                        (10, 30), FONT, 0.7, (0, 255, 255), 2)
            cv2.imshow("live poses (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
