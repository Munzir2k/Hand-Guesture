"""Part 7: live swipe recognition (no actions).   python -m gesture_control.predict_dynamic"""
import time
import cv2
import numpy as np
import torch

from gesture_control.config import load_config
from gesture_control.landmarks import HandTracker, draw, normalize, open_camera, read_frame
from gesture_control.models import load_dynamic
from gesture_control.predict import draw_bars
from gesture_control.sequences import SequenceBuffer

FONT = cv2.FONT_HERSHEY_SIMPLEX


class DynamicPredictor:
    """Wraps the trained GRU: (30,65) sequence -> probability per swipe class."""

    def __init__(self, cfg, device="cpu"):
        self.model, self.classes = load_dynamic(cfg["paths"]["dynamic_weights"], device)
        self.device = device

    @torch.no_grad()
    def __call__(self, seq):
        x = torch.from_numpy(seq).unsqueeze(0).to(self.device)        # (1, 30, 65)
        return torch.softmax(self.model(x), dim=1)[0].cpu().numpy()


def main():
    cfg = load_config()
    predictor = DynamicPredictor(cfg)
    conf_needed = cfg["postprocess"]["dynamic_conf"]
    buf = SequenceBuffer(cfg["gestures"]["seq_len"])
    cap = open_camera(cfg)
    fps, prev = 0.0, time.perf_counter()
    banner, banner_until = "", 0.0

    with HandTracker(cfg) as tracker:
        while True:
            frame = read_frame(cap, cfg)
            if frame is None:
                break
            h, w = frame.shape[:2]

            pts, side = tracker.detect(frame)
            if pts is None:
                buf.clear()                          # a gap breaks the sequence
            else:
                draw(frame, pts)
                buf.add(normalize(pts, side), pts[0, :2])

            if len(buf.wrists) > 1:
                trail = (np.array(buf.wrists) * [w, h]).astype(np.int32)
                cv2.polylines(frame, [trail], False, (255, 0, 255), 2)

            now = time.perf_counter()
            infer_ms = 0.0
            if buf.full():
                t0 = time.perf_counter()
                probs = predictor(buf.features())
                infer_ms = (time.perf_counter() - t0) * 1000
                draw_bars(frame, probs, predictor.classes, y0=80)

                k = int(np.argmax(probs))
                label, conf = predictor.classes[k], float(probs[k])
                travel = buf.travel()
                cv2.putText(frame, f"travel {travel:.2f}", (10, 220), FONT, 0.6, (255, 255, 0), 2)
                if label != "no_motion" and conf >= conf_needed:
                    banner, banner_until = f"{label}  {conf:.2f}", now + 1.0
                    print(f"{time.strftime('%H:%M:%S')}  {label:<12} conf={conf:.2f}  travel={travel:.2f}")
                    buf.clear()                      # report each swipe only once

            if now < banner_until:
                cv2.putText(frame, banner, (w // 2 - 170, h // 2), FONT, 1.4, (0, 0, 255), 3)

            fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
            prev = now
            cv2.putText(frame, f"FPS {fps:.0f}  GRU {infer_ms:.1f} ms  buffer {len(buf.feats)}/{buf.seq_len}",
                        (10, 30), FONT, 0.65, (0, 255, 255), 2)
            cv2.imshow("live swipes (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
