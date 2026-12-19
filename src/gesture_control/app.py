"""Part 9: the gesture controller.
    python -m gesture_control.app --dry-run    (log only, presses nothing)
    python -m gesture_control.app              (live)
Keys in the preview window: p = pause/resume, q = quit.
"""
import argparse
import time
from collections import deque
import cv2
from pyautogui import FailSafeException

from gesture_control.actions import ActionExecutor
from gesture_control.config import load_config
from gesture_control.landmarks import HandTracker, draw, open_camera, read_frame
from gesture_control.postprocess import GestureRecognizer, pick_hand

FONT = cv2.FONT_HERSHEY_SIMPLEX
WINDOW = "gesture control  (p pause | q quit)"


def main():
    parser = argparse.ArgumentParser(description="Hand gesture desktop control")
    parser.add_argument("--dry-run", action="store_true", help="log actions without pressing keys")
    args = parser.parse_args()

    cfg = load_config()
    rec = GestureRecognizer(cfg)
    actions = ActionExecutor(cfg, dry_run=args.dry_run)
    preferred = cfg["postprocess"].get("control_hand", "Right")
    enabled = True
    log = deque(maxlen=5)

    cap = open_camera(cfg)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 480, 360)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)      # preview stays on top
    mode = "DRY RUN" if args.dry_run else "LIVE"
    print(f"[{mode}] Click the window you want to control. "
          "p = pause, q = quit, mouse into a screen corner = emergency stop.")

    with HandTracker(cfg) as tracker:
        try:
            while True:
                frame = read_frame(cap, cfg)
                if frame is None:
                    break
                h, w = frame.shape[:2]
                pts, side = pick_hand(tracker.detect_all(frame), preferred)
                if pts is not None:
                    draw(frame, pts)

                events = rec.update(pts, side)
                if enabled:
                    for ev in events:
                        done = actions.run(ev.name)
                        if done:
                            line = f"{time.strftime('%H:%M:%S')}  {ev.name:<12} -> {done}"
                            log.appendleft(line)
                            print(line + ("   (dry run)" if args.dry_run else ""))

                status = f"{mode}  {'ON' if enabled else 'PAUSED'}"
                color = (0, 255, 0) if enabled else (0, 0, 255)
                cv2.putText(frame, status, (10, 35), FONT, 1.0, color, 2)
                cv2.putText(frame, f"pose: {rec.info['stable']}   mode: {rec.info['mode']}",
                            (10, 70), FONT, 0.7, (255, 255, 0), 2)
                for n, text in enumerate(log):
                    cv2.putText(frame, text, (10, h - 15 - 26 * n), FONT, 0.6, (0, 255, 0), 2)
                cv2.imshow(WINDOW, frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("p"):
                    enabled = not enabled
                    rec.reset()
                    print("resumed" if enabled else "paused")
        except FailSafeException:
            print("Emergency stop (mouse in a screen corner).")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
