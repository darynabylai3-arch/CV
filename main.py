"""
Hand gesture emojis: opens the webcam, tracks hands and shows an emoji for
each gesture.
  - one-hand gesture  -> emoji on the side of the screen where that hand is
  - two-hand gesture  -> emoji in the CENTER of the screen
  - 🫡 (salute)       -> emoji in the CENTER (open hand near the top of the frame)
Press 'q' to quit.

Run:
    ./.venv/bin/python main.py
"""

import os
import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "hand_landmarker.task")
EMOJI_FONT = "/System/Library/Fonts/Apple Color Emoji.ttc"

CAMERA_INDEX = 0
SIDE_EMOJI_PX = 150
TOP_EMOJI_PX = 120
CENTER_EMOJI_PX = 200
CLAP_FLASH_SEC = 0.7

EMOJI = {
    "ok": "\U0001F44C",          # 👌
    "peace": "✌️",     # ✌️
    "crossed": "\U0001F91E",     # 🤞
    "ily": "\U0001F91F",         # 🤟
    "shaka": "\U0001F919",       # 🤙
    "thumbs_down": "\U0001F44E", # 👎
    "thumbs_up": "\U0001F44D",   # 👍
    "open": "✋",            # ✋
    "point": "\U0001FAF5",       # 🫵
    "pray": "\U0001F64F",        # 🙏
    "raised": "\U0001F64C",      # 🙌
    "clap": "\U0001F44F",        # 👏
    "heart": "\U0001FAF6",       # 🫶
    "salute": "\U0001FAE1",      # 🫡
}

# Landmark indices (MediaPipe hand model)
WRIST, THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 0, 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_PIP, MIDDLE_TIP = 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_PIP, PINKY_TIP = 18, 20
MIDDLE_MCP = 9


# ---------------------------------------------------------------- geometry

def dist(a, b):
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


def hand_scale(lm):
    """Hand size in normalized units (wrist -> middle knuckle)."""
    return max(dist(lm[WRIST], lm[MIDDLE_MCP]), 1e-6)


def finger_states(lm):
    wrist = lm[WRIST]
    return {
        "thumb": dist(lm[THUMB_TIP], wrist) > dist(lm[THUMB_IP], wrist) * 1.05,
        "index": dist(lm[INDEX_TIP], wrist) > dist(lm[INDEX_PIP], wrist) * 1.05,
        "middle": dist(lm[MIDDLE_TIP], wrist) > dist(lm[MIDDLE_PIP], wrist) * 1.05,
        "ring": dist(lm[RING_TIP], wrist) > dist(lm[RING_PIP], wrist) * 1.05,
        "pinky": dist(lm[PINKY_TIP], wrist) > dist(lm[PINKY_PIP], wrist) * 1.05,
    }


def is_open(s):
    return s["index"] and s["middle"] and s["ring"] and s["pinky"]


# ---------------------------------------------------------------- one hand

def classify_one(lm):
    """Gesture of a single hand -> emoji key, or None."""
    s = finger_states(lm)
    sc = hand_scale(lm)
    d = lambda a, b: dist(lm[a], lm[b]) / sc  # distance in hand-size units

    # 👌 OK: thumb touches index, other three fingers extended
    if d(THUMB_TIP, INDEX_TIP) < 0.35 and s["middle"] and s["ring"] and s["pinky"]:
        return "ok"

    # 👍 / 👎: only thumb extended, pointing up or down
    if s["thumb"] and not (s["index"] or s["middle"] or s["ring"] or s["pinky"]):
        vertical = (lm[THUMB_MCP].y - lm[THUMB_TIP].y) / sc
        if vertical > 0.3:
            return "thumbs_up"
        if vertical < -0.3:
            return "thumbs_down"
        return None

    # 🤙 shaka: thumb + pinky
    if s["thumb"] and s["pinky"] and not (s["index"] or s["middle"] or s["ring"]):
        return "shaka"

    # 🤟 I love you: thumb + index + pinky
    if s["thumb"] and s["index"] and s["pinky"] and not (s["middle"] or s["ring"]):
        return "ily"

    # ✌️ peace / 🤞 crossed fingers: index + middle
    if s["index"] and s["middle"] and not (s["ring"] or s["pinky"]):
        return "crossed" if d(INDEX_TIP, MIDDLE_TIP) < 0.25 else "peace"

    # 🫵 pointing: index only
    if s["index"] and not (s["middle"] or s["ring"] or s["pinky"]):
        return "point"

    # ✋ open palm
    if is_open(s):
        return "open"

    return None  # fist or unclear


def is_salute(lm, face, w, h):
    """🫡: flat open hand touching the forehead (fingers together, upright, at the face top)."""
    if face is None:
        return False
    s = finger_states(lm)
    if not is_open(s):
        return False
    sc = hand_scale(lm)
    # fingers together: index tip and pinky tip close to each other
    if dist(lm[INDEX_TIP], lm[PINKY_TIP]) / sc > 0.9:
        return False
    # hand upright: fingertips above the wrist
    if lm[MIDDLE_TIP].y > lm[WRIST].y - 0.1:
        return False
    fx, fy, fw, fh = face
    # palm/fingertips sit on the forehead: horizontally inside the face, vertically at the top of it
    tip_x = lm[MIDDLE_TIP].x * w
    tip_y = lm[MIDDLE_TIP].y * h
    in_x = fx - 0.2 * fw < tip_x < fx + 1.2 * fw
    in_y = fy - 0.6 * fh < tip_y < fy + 0.35 * fh
    return in_x and in_y


# ---------------------------------------------------------------- two hands

def classify_pair(a, b):
    """Two-hand gesture -> emoji key, or None."""
    sa, sb = finger_states(a), finger_states(b)
    sc = (hand_scale(a) + hand_scale(b)) / 2
    d = lambda p, q, i, j: dist(p[i], q[j]) / sc

    folded_a = not (sa["middle"] or sa["ring"] or sa["pinky"])
    folded_b = not (sb["middle"] or sb["ring"] or sb["pinky"])

    # 🫶 heart hands: thumbs and index fingers meet, other fingers folded
    if folded_a and folded_b and d(a, b, THUMB_TIP, THUMB_TIP) < 0.8 \
            and d(a, b, INDEX_TIP, INDEX_TIP) < 0.8:
        return "heart"

    both_open = sum([sa["index"], sa["middle"], sa["ring"], sa["pinky"]]) >= 3 and \
                sum([sb["index"], sb["middle"], sb["ring"], sb["pinky"]]) >= 3
    if not both_open:
        return None

    # 🙌 raised hands: both palms up high in the frame
    if a[WRIST].y < 0.35 and b[WRIST].y < 0.35:
        return "raised"

    # 🙏 prayer: open palms together, fingertips close
    if d(a, b, MIDDLE_TIP, MIDDLE_TIP) < 1.0 and max(a[WRIST].y, b[WRIST].y) > 0.35:
        return "pray"

    return None


# ---------------------------------------------------------------- drawing

class EmojiRenderer:
    """Renders colour emoji with Pillow (cached) and alpha-blends them onto frames."""

    def __init__(self):
        self.font = ImageFont.truetype(EMOJI_FONT, 160)
        self.cache = {}

    def _render(self, key, px):
        if (key, px) not in self.cache:
            canvas = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
            ImageDraw.Draw(canvas).text((0, 0), EMOJI[key], font=self.font,
                                        embedded_color=True)
            bbox = canvas.getbbox()
            if bbox:
                canvas = canvas.crop(bbox)
            arr = np.array(canvas)                         # RGBA
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
            self.cache[(key, px)] = cv2.resize(arr, (px, px), interpolation=cv2.INTER_AREA)
        return self.cache[(key, px)]

    def draw(self, frame, key, cx, cy, px):
        img = self._render(key, px)
        h, w = frame.shape[:2]
        x0, y0 = cx - px // 2, cy - px // 2
        x1, y1 = x0 + px, y0 + px
        # clip to frame
        sx0, sy0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(w, x1), min(h, y1)
        if dx1 <= dx0 or dy1 <= dy0:
            return
        src = img[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
        alpha = src[:, :, 3:4].astype(np.float32) / 255.0
        roi = frame[dy0:dy1, dx0:dx1].astype(np.float32)
        frame[dy0:dy1, dx0:dx1] = (src[:, :, :3] * alpha + roi * (1 - alpha)).astype(np.uint8)


# ---------------------------------------------------------------- main loop

def main() -> None:
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)
    renderer = EmojiRenderer()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera. Check camera permissions "
                           "(System Settings -> Privacy & Security -> Camera).")

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    start = time.monotonic()
    wide_time = -1e9   # last time two open hands were far apart
    clap_time = -1e9   # last clap detected

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)  # mirror view: left hand appears on the left
        h, w = frame.shape[:2]
        now = time.monotonic()

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(mp_image, int((now - start) * 1000))
        hands = result.hand_landmarks

        # Largest face, used to find the forehead for 🫡.
        faces = face_cascade.detectMultiScale(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(80, 80))
        face = max(faces, key=lambda f: f[2] * f[3]) if len(faces) else None

        center_key = None

        if len(hands) == 2:
            a, b = hands[0], hands[1]
            center_key = classify_pair(a, b)

            # Clap = two open palms that swing from far apart to together.
            sa, sb = finger_states(a), finger_states(b)
            both_open = sum([sa["index"], sa["middle"], sa["ring"], sa["pinky"]]) >= 3 and \
                        sum([sb["index"], sb["middle"], sb["ring"], sb["pinky"]]) >= 3
            if both_open:
                gap = dist(a[WRIST], b[WRIST]) / ((hand_scale(a) + hand_scale(b)) / 2)
                if gap > 3.0:
                    wide_time = now
                elif gap < 1.2 and now - wide_time < 1.0:
                    clap_time = now
                    wide_time = -1e9

        if center_key is None and now - clap_time < CLAP_FLASH_SEC:
            center_key = "clap"

        salute_hand = None
        for hand_lm in hands:
            if is_salute(hand_lm, face, w, h):
                salute_hand = hand_lm
                break

        # One-hand gestures: a fixed slot on the left or right, depending on which hand shows it.
        left_key = right_key = None
        for hand_lm in hands:
            if hand_lm is salute_hand:
                continue
            key = classify_one(hand_lm)
            if key is None:
                continue
            if hand_lm[WRIST].x < 0.5:
                left_key = left_key or key
            else:
                right_key = right_key or key

        # Fixed slots (never move, never overlap):
        #   left / right  - middle height, for one-hand gestures
        #   top centre    - 🫡 salute at the forehead
        #   middle centre - two-hand gestures and clap
        if salute_hand is not None:
            renderer.draw(frame, "salute", w // 2, int(h * 0.14) + TOP_EMOJI_PX // 2, TOP_EMOJI_PX)
        if center_key:
            renderer.draw(frame, center_key, w // 2, h // 2, CENTER_EMOJI_PX)
        if left_key:
            renderer.draw(frame, left_key, int(w * 0.18), h // 2, SIDE_EMOJI_PX)
        if right_key:
            renderer.draw(frame, right_key, int(w * 0.82), h // 2, SIDE_EMOJI_PX)

        cv2.putText(frame, "q - quit", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow("Hand Emojis", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
