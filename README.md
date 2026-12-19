# ✋ Hand Gesture Desktop & Slide Control

Control your computer with hand gestures through an ordinary webcam: play or pause media, change the volume, scroll pages, take screenshots, and move through PowerPoint slides by swiping.

It runs in **real time on a laptop** (about 30 FPS, under 3 ms per model) and needs **no special hardware**. A 4 GB GPU is enough for training, and inference runs on the CPU.

**Pipeline:** MediaPipe hand landmarks → PyTorch MLP (poses) + GRU (swipes) → post-processing → keyboard and mouse actions

---

## Features

| Gesture | Type | Default action |
|---|---|---|
| ✋ Open palm | pose | Play / pause |
| ✊ Fist | pose | Mute / unmute |
| 👍 Thumbs up | pose | Volume up |
| 👎 Thumbs down | pose | Volume down |
| ✌️ Peace | pose | Screenshot (Win + PrtSc) |
| ☝️ Point | pose | Cursor mode *(planned)* |
| 👉 Swipe right / 👈 left | motion | Next / previous slide (→ / ←) |
| 👆 Swipe up / 👇 down | motion | Scroll up / down |

You can remap every action in `configs/config.yaml` without touching the code.

---

## How it works

```
Webcam frame
   │
   ▼
MediaPipe HandLandmarker ── 21 hand keypoints (x, y, z)
   │
   ├─► normalize ─► 63 features ─► StaticNet (MLP) ─► pose + confidence
   │
   └─► 30-frame window (shape + wrist motion, 65 features/frame)
                                   ─► DynamicNet (GRU) ─► swipe + confidence
   │
   ▼
Post-processing: confidence threshold · 5-of-7 majority vote · hold-still check
                 · edge trigger · motion gating · cooldown
   │
   ▼
pyautogui ─► key press / hotkey / scroll
```

### 1. Hand landmarks
MediaPipe's HandLandmarker runs in **VIDEO mode**. It detects the hand once, then tracks it from frame to frame, which is faster and smoother than detecting it again in every frame. Each frame gives 21 keypoints.

### 2. Normalization
The same gesture should look identical wherever the hand is. Each hand goes through three steps:
1. **Translate.** The wrist becomes the origin, so position no longer matters.
2. **Scale.** The palm length (wrist to middle knuckle) becomes 1, so distance from the camera no longer matters.
3. **Mirror.** Left hands are flipped onto right hands, so one model serves both hands.

After that, only the hand's *shape* is left. That's why a small model is enough.

### 3. Pose model: StaticNet (MLP)
`63 → 128 → 64 → 7` with BatchNorm, ReLU and Dropout (about 18k parameters). Training uses:
- **augmentation:** random rotation of ±15°, scale of ±10% and landmark jitter
- **label smoothing**, which keeps confidence scores meaningful for thresholding
- a **leak-free validation split**, where blocks of consecutive frames stay together so near-duplicate frames can't inflate accuracy

### 4. Swipe model: DynamicNet (GRU)
A swipe is a *movement*, so a single frame can't capture it. Each frame becomes 65 features: the 63 shape values plus the wrist's displacement since the start of the window. A 2-layer GRU (hidden size 64) reads 30 frames (about 1 second) and classifies the movement. Augmentation covers what the small dataset can't:
- time warping (±20% speed)
- path scaling (0.6–1.3×)
- synthetic slow drift for the `no_motion` class

### 5. Post-processing: from noisy frames to clean events
Raw predictions arrive 30 times a second. Five filters turn them into single, deliberate actions:

| Filter | Prevents |
|---|---|
| Confidence threshold (0.8 / 0.85) | acting on uncertain frames |
| Majority vote (5 of the last 7 frames) | 1–2 frame flicker |
| Edge trigger | one held fist firing 30 times a second |
| Hold-still check (~0.5 s) | poses you only pass through; the swipe palm triggering play/pause |
| Motion gating + 1 s cooldown | accidental swipes and double triggers |

---

## Results

| Model | Data | Validation accuracy |
|---|---|---|
| StaticNet (poses) | 1,400 frames, 7 classes | _fill in after retraining_ |
| DynamicNet (swipes) | 260 sequences, 5 classes | 98% |

![Pose model training](reports/static_training.png)
![Swipe model training](reports/dynamic_training.png)

> All data was recorded by one person in one setting. Performance for other users or lighting conditions may be lower. Recording your own data takes about 15 minutes (see below).

---

## Project structure

```
├── configs/config.yaml          # every setting: paths, thresholds, training, action mapping
├── src/gesture_control/
│   ├── config.py                # YAML loader (resolves paths from the project root)
│   ├── landmarks.py             # webcam + MediaPipe tracking + normalization
│   ├── collect.py               # record pose data
│   ├── collect_dynamic.py       # record swipe sequences
│   ├── sequences.py             # rolling 30-frame window and sequence features
│   ├── models.py                # StaticNet (MLP) and DynamicNet (GRU)
│   ├── train.py                 # training, augmentation, evaluation plots
│   ├── predict.py               # live pose demo
│   ├── predict_dynamic.py       # live swipe demo
│   ├── postprocess.py           # GestureRecognizer: votes, gating, cooldown -> events
│   ├── actions.py               # event -> key press / hotkey / scroll
│   └── app.py                   # the controller
├── reports/                     # training curves and confusion matrices
├── data/raw/                    # recorded datasets (not committed)
└── weights/                     # model files (not committed)
```

---

## Setup

**Requirements:** Windows 10/11, Python 3.10+, a webcam. A CUDA GPU is optional.

```bash
git clone https://github.com/Munzir2k/Hand-Guesture.git
cd Hand-Guesture
conda create -n gesture python=3.11 -y
conda activate gesture
pip install -r requirements.txt
pip install -e .
```

Download the MediaPipe hand model into `weights/`:
```bash
curl -L -o weights/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

---

## Usage

### 1. Check the tracking
```bash
python -m gesture_control.landmarks
```

### 2. Record your data
```bash
python -m gesture_control.collect            # poses: 0-9 pick, r record 100 frames, q quit
python -m gesture_control.collect --show     # stats + plot
python -m gesture_control.collect_dynamic    # swipes: r records 10 takes
python -m gesture_control.collect_dynamic --show
```
Aim for about 200 frames per pose and about 50 takes per swipe. Vary position, distance and angle while recording.

### 3. Train
```bash
python -m gesture_control.train --model static
python -m gesture_control.train --model dynamic
```

### 4. Try the models live (no actions)
```bash
python -m gesture_control.predict            # poses
python -m gesture_control.predict_dynamic    # swipes
python -m gesture_control.postprocess        # final events + false-trigger counter
```

### 5. Run the controller
```bash
python -m gesture_control.app --dry-run      # log only
python -m gesture_control.app                # live
```
Click the window you want to control (YouTube, PowerPoint in slideshow mode with F5, a browser, and so on).
**Keys in the preview window:** `p` pauses or resumes, `q` quits. **Emergency stop:** move the mouse into any screen corner.

---

## Configuration

Everything is set in `configs/config.yaml`. Some examples:

```yaml
postprocess:
    static_conf: 0.8        # minimum pose confidence
    vote_window: 7          # majority vote over 7 frames...
    vote_min: 5             # ...the winner needs 5 of them
    cooldown_s: 1.0         # seconds between two actions
    motion_threshold: 0.15  # wrist travel needed before the swipe model runs

actions:
    fist:        { type: press,  key: volumemute }
    thumbs_down: { type: press,  key: volumedown }
    peace:       { type: hotkey, keys: [win, printscreen] }
    swipe_right: { type: press,  key: right }
    swipe_up:    { type: scroll, amount: 400 }
```

---

## Roadmap
- [x] Hand tracking and normalization
- [x] Pose classifier (MLP) and swipe classifier (GRU)
- [x] Post-processing and keyboard actions
- [ ] Cursor mode: point to move the mouse, thumb tuck to click
- [ ] ONNX export and latency benchmark

---

## Tech stack
Python · MediaPipe Tasks · OpenCV · PyTorch · scikit-learn · NumPy · pyautogui · Matplotlib

## License
MIT
