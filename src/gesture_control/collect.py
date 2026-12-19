"""Part 3: record static hand poses -> data/raw/static.npz

Keys:  0-9 pick pose | r record a burst | q quit (auto-saves)
Check: python -m gesture_control.collect --show
"""
import argparse
import time
import cv2
import numpy as np

from gesture_control.config import load_config
from gesture_control.landmarks import (HAND_CONNECTIONS, HandTracker, draw,
                                       normalize, open_camera, read_frame)

FONT = cv2.FONT_HERSHEY_SIMPLEX


def load_existing(path, classes):
    """Load earlier recordings so new ones are appended, not overwritten."""
    if not path.exists():
        return [], []
    data = np.load(path)
    saved = [str(c) for c in data["classes"]]
    if classes[:len(saved)] != saved:          # new classes may only be added at the end
        raise ValueError(f"{path.name} has classes {saved} but config has {classes}. "
                         "Fix the config or rename the old file.")
    return list(data["X"]), list(data["y"])


def save(path, X, y, classes):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path,
                        X=np.array(X, dtype=np.float32),
                        y=np.array(y, dtype=np.int64),
                        classes=np.array(classes))
    print(f"saved {len(X)} samples -> {path}")


def class_counts(y, n):
    return np.bincount(np.array(y, dtype=np.int64), minlength=n) if y else np.zeros(n, int)


def collect(cfg, burst):
    classes = cfg["gestures"]["static"]
    path = cfg["paths"]["static_data"]
    X, y = load_existing(path, classes)

    current = 0            # index of the pose being recorded
    remaining = 0          # frames left in the current burst
    countdown_end = None   # time when recording starts

    cap = open_camera(cfg)
    with HandTracker(cfg) as tracker:
        while True:
            frame = read_frame(cap, cfg)
            if frame is None:
                break
            pts, side = tracker.detect(frame)
            if pts is not None:
                draw(frame, pts)

            now = time.perf_counter()
            if countdown_end is not None and now >= countdown_end:
                countdown_end, remaining = None, burst

            # --- record: only frames where a hand was found ---
            if remaining > 0 and pts is not None:
                X.append(normalize(pts, side))
                y.append(current)
                remaining -= 1
                if remaining == 0:
                    save(path, X, y, classes)

            # --- on-screen info ---
            counts = class_counts(y, len(classes))
            for i, name in enumerate(classes):
                color = (0, 255, 255) if i == current else (200, 200, 200)
                cv2.putText(frame, f"{i}: {name:<10} {counts[i]}", (10, 25 + 22 * i),
                            FONT, 0.55, color, 2)
            if countdown_end is not None:
                status, color = f"GET READY  {countdown_end - now:.1f}s", (0, 165, 255)
            elif remaining > 0:
                status, color = f"RECORDING {classes[current]}  {burst - remaining}/{burst}", (0, 0, 255)
            else:
                status, color = "0-9 pick | r record | q quit", (0, 255, 0)
            if pts is None:
                status += "   (no hand)"
            cv2.putText(frame, status, (10, frame.shape[0] - 15), FONT, 0.6, color, 2)
            cv2.imshow("collect static (q to quit)", frame)

            # --- keys ---
            key = cv2.waitKey(1) & 0xFF
            busy = remaining > 0 or countdown_end is not None
            if key == ord("q"):
                break
            if not busy and ord("0") <= key <= ord("9") and key - ord("0") < len(classes):
                current = key - ord("0")
            if not busy and key == ord("r"):
                countdown_end = now + 2.0

    cap.release()
    cv2.destroyAllWindows()
    if X:
        save(path, X, y, classes)


def show(cfg):
    """Print dataset stats and plot 5 random recorded hands per class."""
    import matplotlib.pyplot as plt

    data = np.load(cfg["paths"]["static_data"])
    X, y = data["X"], data["y"]
    classes = [str(c) for c in data["classes"]]

    print(f"X: {X.shape} {X.dtype}   y: {y.shape}")
    for i, name in enumerate(classes):
        print(f"  {i} {name:<10} {(y == i).sum()}")
    print("any NaN:", bool(np.isnan(X).any()))
    print("wrist always at origin:", bool(np.allclose(X[:, :3], 0)))

    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, len(classes), figsize=(3 * len(classes), 3.3))
    for i, (ax, name) in enumerate(zip(axes, classes)):
        idx = np.flatnonzero(y == i)
        picks = rng.choice(idx, size=min(5, len(idx)), replace=False) if len(idx) else []
        for k, j in enumerate(picks):
            p = X[j].reshape(21, 3)
            for a, b in HAND_CONNECTIONS:
                ax.plot(p[[a, b], 0], p[[a, b], 1], color=f"C{k}", alpha=0.7)
        ax.set_title(f"{name} ({len(idx)})")
        ax.invert_yaxis()          # image y grows downward
        ax.set_aspect("equal")
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Record static gesture data")
    parser.add_argument("--burst", type=int, default=100, help="frames per 'r' press")
    parser.add_argument("--show", action="store_true", help="inspect saved data instead")
    args = parser.parse_args()
    cfg = load_config()
    show(cfg) if args.show else collect(cfg, args.burst)


if __name__ == "__main__":
    main()
