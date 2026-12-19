"""Part 8: turn raw per-frame predictions into clean, one-shot gesture events.
    python -m gesture_control.postprocess      (shows + logs events, presses nothing)
"""
import time
from collections import Counter, deque
from dataclasses import dataclass
import cv2
import numpy as np

from gesture_control.config import load_config
from gesture_control.landmarks import HandTracker, draw, normalize, open_camera, read_frame
from gesture_control.predict import StaticPredictor
from gesture_control.predict_dynamic import DynamicPredictor
from gesture_control.sequences import SequenceBuffer

FONT = cv2.FONT_HERSHEY_SIMPLEX
MODE_POSES = {"point"}          # switches a mode (cursor, Part 10) instead of firing an action


@dataclass
class Event:
    kind: str       # "static" or "swipe"
    name: str       # e.g. "fist", "swipe_left"
    conf: float
    time: float


def pick_hand(hands, preferred):
    """The control hand: the preferred side if it is visible, else the first hand."""
    for pts, side in hands:
        if side == preferred:
            return pts, side
    return hands[0] if hands else (None, None)


class GestureRecognizer:
    """Feed it one frame at a time; it returns an Event only when a gesture should fire."""

    def __init__(self, cfg):
        pp = cfg["postprocess"]
        self.static = StaticPredictor(cfg)
        self.dynamic = DynamicPredictor(cfg)
        self.buf = SequenceBuffer(cfg["gestures"]["seq_len"])

        self.static_conf = pp["static_conf"]
        self.dynamic_conf = pp["dynamic_conf"]
        self.vote_min = pp["vote_min"]
        self.votes = deque(maxlen=pp["vote_window"])
        self.cooldown = pp["cooldown_s"]
        self.motion_threshold = pp["motion_threshold"]
        self.hold_frames = pp.get("hold_frames", 15)
        self.still_threshold = pp.get("still_threshold", 0.06)
        self.recent_wrists = deque(maxlen=self.hold_frames)

        self.stable = "none"        # pose after voting
        self.stable_count = 0       # frames the stable pose has lasted
        self.fired = False          # has this stable pose already fired?
        self.last_action = -1e9
        self.info = {}

    def reset(self):
        self.buf.clear()
        self.votes.clear()
        self.recent_wrists.clear()
        self.stable, self.stable_count, self.fired = "none", 0, False

    def _cooling(self, now):
        return now - self.last_action < self.cooldown

    def update(self, pts, side, now=None):
        now = time.perf_counter() if now is None else now
        if pts is None:                                    # no hand -> forget everything
            self.reset()
            self.info = {"raw": "-", "conf": 0.0, "stable": "none", "travel": 0.0,
                         "gru": "-", "cooldown": 0.0, "mode": "-"}
            return []

        feat, wrist = normalize(pts, side), pts[0, :2]
        self.buf.add(feat, wrist)
        self.recent_wrists.append(wrist)
        events = []

        # 1. STATIC: confidence threshold -> majority vote -> stable pose
        probs = self.static(feat)
        k = int(np.argmax(probs))
        raw, conf = self.static.classes[k], float(probs[k])
        self.votes.append(raw if conf >= self.static_conf else "none")
        top, count = Counter(self.votes).most_common(1)[0]
        new_stable = top if count >= self.vote_min else "none"
        if new_stable != self.stable:                      # pose changed -> may fire again
            self.stable, self.stable_count, self.fired = new_stable, 0, False
        self.stable_count += 1

        # 2. DYNAMIC: run the GRU only if the wrist really moved (motion gating)
        travel = self.buf.travel()
        gru = "gated"
        if self.buf.full() and travel >= self.motion_threshold:
            dprobs = self.dynamic(self.buf.features())
            j = int(np.argmax(dprobs))
            dlabel, dconf = self.dynamic.classes[j], float(dprobs[j])
            gru = f"{dlabel} {dconf:.2f}"
            if dlabel != "no_motion" and dconf >= self.dynamic_conf and not self._cooling(now):
                events.append(Event("swipe", dlabel, dconf, now))
                self.last_action = now
                self.buf.clear()
                self.fired = True                          # the palm used to swipe must not fire

        # 3. STATIC EVENT: new pose + held still long enough + not cooling down
        w = np.asarray(self.recent_wrists)
        still = (len(w) == self.hold_frames and
                 float(np.linalg.norm(w.max(axis=0) - w.min(axis=0))) < self.still_threshold)
        if (not events and not self.fired
                and self.stable != "none" and self.stable not in MODE_POSES
                and self.stable_count >= self.hold_frames and still
                and not self._cooling(now)):
            events.append(Event("static", self.stable, conf, now))
            self.last_action = now
            self.fired = True                              # edge trigger: once per pose

        self.info = {"raw": raw, "conf": conf, "stable": self.stable, "travel": travel, "gru": gru,
                     "cooldown": max(0.0, self.cooldown - (now - self.last_action)),
                     "mode": "cursor" if self.stable in MODE_POSES else "gestures"}
        return events


def main():
    cfg = load_config()
    rec = GestureRecognizer(cfg)
    preferred = cfg["postprocess"].get("control_hand", "Right")
    log, counts = deque(maxlen=6), Counter()
    flash, flash_until = "", 0.0
    t_start = time.perf_counter()
    cap = open_camera(cfg)
    fps, prev = 0.0, time.perf_counter()

    with HandTracker(cfg) as tracker:
        while True:
            frame = read_frame(cap, cfg)
            if frame is None:
                break
            h, w = frame.shape[:2]
            pts, side = pick_hand(tracker.detect_all(frame), preferred)
            if pts is not None:
                draw(frame, pts)

            for ev in rec.update(pts, side):
                counts[ev.name] += 1
                log.appendleft(f"{time.strftime('%H:%M:%S')}  {ev.kind:<6} {ev.name:<12} {ev.conf:.2f}")
                print(log[0])
                flash, flash_until = ev.name.upper(), time.perf_counter() + 0.8

            i = rec.info
            lines = [f"raw     {i['raw']} {i['conf']:.2f}",
                     f"stable  {i['stable']}   mode: {i['mode']}",
                     f"travel  {i['travel']:.2f}   GRU: {i['gru']}",
                     f"cooldown {i['cooldown']:.1f}s"]
            for n, text in enumerate(lines):
                cv2.putText(frame, text, (10, 60 + 24 * n), FONT, 0.6, (255, 255, 0), 2)
            for n, text in enumerate(log):
                cv2.putText(frame, text, (10, h - 15 - 22 * n), FONT, 0.5, (0, 255, 0), 1)
            if time.perf_counter() < flash_until:
                cv2.putText(frame, flash, (w // 2 - 140, h // 2), FONT, 1.5, (0, 0, 255), 4)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
            prev = now
            cv2.putText(frame, f"FPS {fps:.0f}", (10, 30), FONT, 0.7, (0, 255, 255), 2)
            cv2.imshow("events (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    minutes = (time.perf_counter() - t_start) / 60
    print(f"\n{sum(counts.values())} events in {minutes:.1f} min: {dict(counts)}")


if __name__ == "__main__":
    main()
