# Head Circle

Opens the webcam and draws a circle around your head in real time (OpenCV, Haar face detection).

## Setup

```bash
cd /Users/darn/head_circle
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
```

## Run

```bash
./.venv/bin/python main.py
```

Press **q** in the window to quit.

On first run macOS asks for camera access for your terminal app. If the camera stays black, allow it in
System Settings → Privacy & Security → Camera.

## Tuning (top of `main.py`)

- `HEAD_SCALE` — circle size relative to the face
- `HEAD_UP_SHIFT` — moves the circle center up toward the top of the head
- `SMOOTHING` — less jitter (higher) vs. faster response (lower)
- `CAMERA_INDEX` — change if you have several cameras
