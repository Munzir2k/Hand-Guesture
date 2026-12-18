# ✋ GestureControl: Real-Time Hand Gesture Desktop Control

Control your computer with hand gestures through a regular webcam: change slides, play/pause media, adjust volume, scroll, and move the mouse.
Runs in real time on a laptop (30+ FPS on CPU, works on a 4 GB GPU).

[DEMO GIF]

---

## Features
| Gesture | Type | Action |
|---|---|---|
| Open palm | Static | Play / Pause |
| Fist | Static | Mute |
| Thumbs up | Static | Volume up |
| Peace sign | Static | Screenshot |
| Point (index finger) | Static | Mouse mode: fingertip moves the cursor |
| Thumb touches index knuckle (while pointing) | Static | Left click |
| Swipe left / right | Dynamic | Previous / Next slide |
| Swipe up / down | Dynamic | Scroll up / down |

---

## Architecture

```
Webcam frame (640x480)
      │
      ▼
MediaPipe HandLandmarker (pretrained)  ──►  21 hand keypoints (x, y, z)
      │
      ▼
Normalization (wrist origin + palm-size scaling)  ──►  63 features
      │
      ├──►  StaticNet (MLP)      ──► pose class      (every frame)
      │
      └──►  30-frame buffer ──► DynamicNet (GRU) ──► motion class (only when hand moves)
                                     │
                                     ▼
              Post-processing: confidence threshold · majority vote ·
              edge triggering · cooldown · motion gating
                                     │
                                     ▼
                         OS actions via pyautogui
```

The system is split into two stages:
1. **Perception:** a pretrained MediaPipe model finds the hand and outputs 21 landmarks.
2. **Recognition:** my own PyTorch models, trained on a custom dataset, classify those landmarks into gestures.

---

## How It Works

### 1. Hand landmark detection
MediaPipe's HandLandmarker returns 21 keypoints per hand. Important indices:

| Index | Point |
|---|---|
| 0 | Wrist |
| 4 | Thumb tip |
| 6 | Index finger knuckle (PIP) |
| 8 | Index fingertip |
| 9 | Middle finger base (MCP) |
| 12 | Middle fingertip |

`x` and `y` are normalized to 0–1 by image width and height, and `z` is relative depth.
VIDEO running mode tracks the hand between frames instead of re-detecting it every frame, which is faster and more stable.

### 2. Feature normalization
Raw coordinates depend on *where* the hand is and *how far* it is from the camera. To make the model learn only hand **shape**:
- **Translation invariance:** subtract the wrist (landmark 0) from all points.
- **Scale invariance:** divide by the wrist → middle-finger-base distance (palm size).

Result: a 63-dimensional vector (21 × 3) that looks the same whether the hand is near, far, left or right.

### 3. Why landmarks instead of a CNN on raw pixels?
| | CNN on images | Landmarks + MLP |
|---|---|---|
| Input size | ~900,000 values | 63 values |
| Data needed | Thousands of images per class | ~300 samples per class |
| Sensitive to background / lighting / skin tone | Yes | No (handled by MediaPipe) |
| Training time | Minutes to hours on GPU | < 1 minute |
| Model size | MBs | ~15 KB |

### 4. Static gesture model: StaticNet (MLP)
```
Linear(63→128) → BatchNorm → ReLU → Dropout(0.3)
Linear(128→64) → BatchNorm → ReLU → Dropout(0.3)
Linear(64→num_classes)
```
A single frame's pose is a fixed-size vector, so a small fully connected network is enough.
BatchNorm stabilizes training, and Dropout prevents memorizing one person's hand.

### 5. Dynamic gesture model: DynamicNet (GRU)
- Input: a sequence of 30 frames (~1 second), each with 65 features: the 63 shape features plus 2 for wrist displacement since the first frame.
- A 2-layer GRU (hidden size 64) reads frames in order. Its final hidden state summarizes the motion trajectory, and a linear layer classifies it.
- **Why a GRU:** a swipe is defined by change over time, which a single frame cannot capture. A GRU has fewer parameters than an LSTM and performs similarly on short sequences.

### 6. Data augmentation
Applied on the fly during training:
- Random rotation (±17°)
- Random scaling (0.9–1.1×)
- Gaussian noise (σ = 0.01) to simulate landmark jitter

### 7. Training
- Stratified 80/20 train/validation split
- AdamW optimizer (lr 1e-3, weight decay 1e-4) with a cosine learning-rate schedule
- Cross-entropy loss with label smoothing 0.05, which keeps confidence scores calibrated for thresholding
- The best checkpoint is saved by validation accuracy

### 8. Real-time post-processing (false-trigger prevention)
A 98%-accurate per-frame model at 30 FPS would still misfire roughly once per second. These layers make it usable:
1. **Confidence threshold:** predictions below 0.8 count as `none`.
2. **Majority voting:** a gesture must win 5 of the last 7 frames (~150 ms delay, a deliberate stability trade-off).
3. **Edge triggering:** an action fires when the pose *changes*, not on every frame it is held.
4. **Cooldown:** 1 second between actions.
5. **Motion gating:** the GRU runs only when the wrist moves more than 15% of the frame within the window.
6. **Mode priority:** in mouse mode (point), motion never triggers swipes.
7. **Cursor smoothing:** an exponential moving average (α = 0.3) removes jitter, and the inner 60% of the frame maps to the full screen.

---

## Project Structure
```
gesture-control/
├── hand.py          # MediaPipe landmarker setup + normalization
├── collect.py       # Webcam data collection tool
├── models.py        # StaticNet, DynamicNet, augmentation
├── train.py         # Training + evaluation
├── app.py           # Real-time gesture control
├── hand_landmarker.task   # MediaPipe model (download separately)
├── static.npz / dynamic.npz   # Collected datasets
├── static.pt / dynamic.pt     # Trained weights
├── assets/          # Demo GIF, confusion matrices
└── README.md
```

---

## Setup

**Requirements:** Python 3.10+, a webcam, Windows/Linux/macOS. A GPU is optional.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install mediapipe opencv-python torch scikit-learn pyautogui numpy
```

Download the hand landmark model into the project folder:
```
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

> Note: MediaPipe 1.x removed the legacy `mp.solutions.hands` API. This project uses the newer Tasks API (`mediapipe.tasks.python.vision.HandLandmarker`).

---

## Usage

### 1. Collect data
```bash
python collect.py
```
| Key | Action |
|---|---|
| `0`–`5` | Start recording a static gesture (open_palm, fist, point, thumbs_up, peace, none) |
| `Space` | Stop recording a static gesture |
| `a` `s` `d` `f` `g` | Record one 30-frame dynamic sample (swipe_left, swipe_right, swipe_up, swipe_down, no_motion) |
| `q` | Save and quit |

Tips: record ~300 samples per static gesture while slowly rotating and moving your hand, and ~50 samples per swipe.
Fill the `none` and `no_motion` classes with random movements so the model learns what *not* to react to.

### 2. Train
```bash
python train.py
```
Prints training progress, a classification report and a confusion matrix, and saves `static.pt` and `dynamic.pt`.

### 3. Run
```bash
python app.py
```
Press `q` to quit. Moving the mouse to a screen corner triggers pyautogui's failsafe stop.

---

## Results
| Model | Classes | Val accuracy | Params | Inference |
|---|---|---|---|---|
| StaticNet (MLP) | 6 | __% | ~17k | __ ms |
| DynamicNet (GRU) | 5 | __% | ~50k | __ ms |

End-to-end latency: __ ms per frame (__ FPS) on <your CPU/GPU>

[CONFUSION MATRIX]

### Ablation study
| Setting | Static val accuracy |
|---|---|
| Raw coordinates (no normalization) | __% |
| Normalized, no augmentation | __% |
| Normalized + augmentation (final) | __% |

---

## Design Decisions & Trade-offs
- **Two-stage pipeline** (pretrained perception + custom recognition): data-efficient and robust to background and lighting.
- **MLP for poses, GRU for motion:** each model matches the structure of its input (a fixed vector vs a sequence).
- **Majority voting vs latency:** ~150 ms of added delay in exchange for near-zero false triggers.
- **Motion gating:** avoids running the sequence model on every frame and stops a still hand from being classified as a swipe.

## Limitations
- Single hand only
- Sensitive to fast motion blur in low light
- Trained mostly on one person's hands, so more diverse data would improve generalization

## Future Work
- ONNX export + ONNX Runtime benchmark
- Configurable gesture → action mapping per application
- Two-hand gestures
- Compare GRU vs 1D-CNN vs a tiny Transformer for dynamic gestures

## Tech Stack
Python · PyTorch · MediaPipe · OpenCV · scikit-learn · pyautogui