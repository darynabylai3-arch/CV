# CV: Hand Gesture Emojis

Opens the webcam, tracks your hands in real time (MediaPipe) and shows an emoji for each gesture.
Face detection (OpenCV Haar) is used to recognize the 🫡 salute at the forehead.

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

## Gestures and where the emoji appears

| Where | Gesture | Emoji |
|---|---|---|
| Left side (one hand, left) | OK (thumb touches index) | 👌 |
| Left side | Peace (index + middle) | ✌️ |
| Left side | Crossed fingers (index + middle touching) | 🤞 |
| Left side | Love you (thumb + index + pinky) | 🤟 |
| Left side | Shaka (thumb + pinky) | 🤙 |
| Left side | Thumb down | 👎 |
| Left side | Thumb up | 👍 |
| Left side | Open palm | ✋ |
| Left side | Index finger only | 🫵 |
| Right side | Same gestures as the left hand | same emojis |
| Top centre | Open flat hand at the forehead | 🫡 |
| Centre | Both palms together | 🙏 |
| Centre | Both hands raised | 🙌 |
| Centre | Two palms clapping | 👏 |
| Centre | Both hands forming a heart | 🫶 |

Left and right slots are at middle height. The emoji for a one-hand gesture appears on the side of the hand that shows it.

## Tuning (top of `main.py`)

- `SIDE_EMOJI_PX`, `TOP_EMOJI_PX`, `CENTER_EMOJI_PX` — emoji sizes
- `CLAP_FLASH_SEC` — how long 👏 stays on screen
- `CAMERA_INDEX` — change if you have several cameras

## Not implemented

- 👋 (waving) needs motion tracking.
- 💪 (flexed biceps) needs full-body pose.
- 🫡 uses a rough forehead check, so it may need adjusting for your camera position.

## Files

- `main.py` — the app
- `hand_landmarker.task` — MediaPipe hand model (required)
- `requirements.txt` — Python dependencies
