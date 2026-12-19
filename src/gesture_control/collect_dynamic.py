"""Part 6: record swipe sequences -> data/raw/dynamic.npz

Keys:  0-9 pick gesture | r record a set of takes | q quit (auto-saves)
Check: python -m gesture_control.collect_dynamic --show
"""
import argparse
import time
import cv2
import numpy as np

from gesture_control.collect import class_counts, load_existing, save
from gesture_control.config import load_config
from gesture_control.landmarks import HandTracker, draw, normalize, open_camera, read_frame
from gesture_control.sequences import MOTION_SCALE, SequenceBuffer

FONT = cv2.FONT_HERSHEY_SIMPLEX


def collect(cfg, takes, pause):
    classes = cfg["gestures"]["dynamic"]
    seq_len = cfg["gestures"]["seq_len"]
    path = cfg["paths"]["dynamic_data"]
    X, y = load_existing(path, classes)

    buf = SequenceBuffer(seq_len)
    current = 0
    state = "idle"          # idle -> wait -> record -> wait -> record ... -> idle
    takes_left = 0
    wait_until = 0.0

    cap = open_camera(cfg)
    with HandTracker(cfg) as tracker:
        while True:
            frame = read_frame(cap, cfg)
            if frame is None:
                break
            h, w = frame.shape[:2]
            pts, side = tracker.detect(frame)
            if pts is not None:
                draw(frame, pts)
            now = time.perf_counter()

            # --- state machine ---
            if state == "wait" and now >= wait_until:
                state = "record"
                buf.clear()
            elif state == "record":
                if pts is None:                                   # hand lost -> discard take
                    print("hand lost, take discarded")
                    state, wait_until = "wait", now + pause
                else:
                    buf.add(normalize(pts, side), pts[0, :2])
                    if buf.full():
                        X.append(buf.features())
                        y.append(current)
                        takes_left -= 1
                        if takes_left == 0:
                            state = "idle"
                            save(path, X, y, classes)
                        else:
                            state, wait_until = "wait", now + pause

            # --- wrist trail while recording ---
            if state == "record" and len(buf.wrists) > 1:
                trail = (np.array(buf.wrists) * [w, h]).astype(np.int32)
                cv2.polylines(frame, [trail], False, (255, 0, 255), 3)

            # --- on-screen info ---
            counts = class_counts(y, len(classes))
            for i, name in enumerate(classes):
                color = (0, 255, 255) if i == current else (200, 200, 200)
                cv2.putText(frame, f"{i}: {name:<12} {counts[i]}", (10, 25 + 22 * i),
                            FONT, 0.55, color, 2)
            if state == "wait":
                status, color = f"GET READY ({takes_left} left)  {wait_until - now:.1f}s", (0, 165, 255)
            elif state == "record":
                status, color = f"GO!  {classes[current]}  {len(buf.feats)}/{seq_len}", (0, 0, 255)
            else:
                status, color = "0-9 pick | r record | q quit", (0, 255, 0)
            if pts is None:
                status += "   (no hand)"
            cv2.putText(frame, status, (10, h - 15), FONT, 0.65, color, 2)
            cv2.imshow("collect swipes (q to quit)", frame)

            # --- keys ---
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if state == "idle" and ord("0") <= key <= ord("9") and key - ord("0") < len(classes):
                current = key - ord("0")
            if state == "idle" and key == ord("r"):
                takes_left, state, wait_until = takes, "wait", now + 2.0

    cap.release()
    cv2.destroyAllWindows()
    if X:
        save(path, X, y, classes)


def show(cfg):
    """Print dataset stats and plot the recorded wrist paths per class."""
    import matplotlib.pyplot as plt

    data = np.load(cfg["paths"]["dynamic_data"])
    X, y = data["X"], data["y"]
    classes = [str(c) for c in data["classes"]]
    print(f"X: {X.shape} {X.dtype}   y: {y.shape}")
    for i, name in enumerate(classes):
        print(f"  {i} {name:<12} {(y == i).sum()}")
    print("any NaN:", bool(np.isnan(X).any()))

    fig, axes = plt.subplots(1, len(classes), figsize=(3.2 * len(classes), 3.5))
    for i, (ax, name) in enumerate(zip(axes, classes)):
        idx = np.flatnonzero(y == i)
        for j in idx[:40]:
            path = X[j][:, 63:65] / MOTION_SCALE          # back to frame units
            ax.plot(path[:, 0], path[:, 1], alpha=0.4)
            ax.plot(path[-1, 0], path[-1, 1], "o", ms=3)   # dot = end of the move
        ax.set_title(f"{name} ({len(idx)})")
        ax.set_xlim(-0.7, 0.7)
        ax.set_ylim(0.7, -0.7)                             # image y grows downward
        ax.set_aspect("equal")
        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5)
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Record swipe sequences")
    parser.add_argument("--takes", type=int, default=10, help="sequences per 'r' press")
    parser.add_argument("--pause", type=float, default=1.0, help="seconds between takes")
    parser.add_argument("--show", action="store_true", help="inspect saved data instead")
    args = parser.parse_args()
    cfg = load_config()
    show(cfg) if args.show else collect(cfg, args.takes, args.pause)


if __name__ == "__main__":
    main()
