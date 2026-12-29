import time
import cv2
import joblib
import mediapipe as mp
import numpy as np
import tkinter as tk
from collections import deque, Counter
from PIL import Image, ImageTk
from pynput.keyboard import Controller, Key
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = "hand_landmarker.task"
RF_PATH = "model/rf.pkl"
CONFIDENCE_MIN = 0.75
WINDOW = 8
VOTE_REQUIRED = 6
COOLDOWN_SEC = 1.5
CAMERA_MAX_INDEX = 15
PREVIEW_W, PREVIEW_H = 320, 240
PREVIEW_POS = "top-right"
MARGIN = 20

KEY_MAP = {
    "open_palm":  "k",
    "two_finger": Key.up,
    "index_up":   Key.down,
    "pinch":      "m",
    "none":       None,
}

def normalize(landmarks):
    pts = np.array([[lm.x, lm.y] for lm in landmarks])
    pts = pts - pts[0]
    scale = np.abs(pts).max() or 1.0
    return (pts / scale).flatten().reshape(1, -1)

def find_camera(max_index=CAMERA_MAX_INDEX):
    print("Probing for a working camera...")
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        ok, frame = cap.read()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            print(f"  index {idx}: OK ({w}x{h})")
            return idx, cap
        print(f"  index {idx}: opened but no frame, skipping")
        cap.release()
    raise RuntimeError(
        f"No working camera in 0..{max_index - 1}. "
        "Check `ls /dev/video*` and that Android Webcam is streaming."
    )

clf = joblib.load(RF_PATH)
print(f"Loaded classifier from {RF_PATH}; classes = {list(clf.classes_)}")

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)

CAM_INDEX, cap = find_camera()
start = time.time()

kb = Controller()
history = deque(maxlen=WINDOW)
last_fired = 0.0
last_fired_label = None

root = tk.Tk()
root.title("GestureGroove")
root.configure(bg="black")
root.attributes("-topmost", True)
root.resizable(False, False)

sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
pos_map = {
    "top-left":     (MARGIN, MARGIN),
    "top-right":    (sw - PREVIEW_W - MARGIN, MARGIN),
    "bottom-left":  (MARGIN, sh - PREVIEW_H - MARGIN - 40),
    "bottom-right": (sw - PREVIEW_W - MARGIN, sh - PREVIEW_H - MARGIN - 40),
}
px, py = pos_map[PREVIEW_POS]
root.geometry(f"{PREVIEW_W}x{PREVIEW_H}+{px}+{py}")

preview_label = tk.Label(root, bg="black", bd=0)
preview_label.pack(fill="both", expand=True)

def update_preview(frame_bgr):
    small = cv2.resize(frame_bgr, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    tkimg = ImageTk.PhotoImage(Image.fromarray(rgb))
    preview_label.configure(image=tkimg)
    preview_label.image = tkimg

window_close_requested = False

def on_close():
    global window_close_requested
    window_close_requested = True

root.protocol("WM_DELETE_WINDOW", on_close)

try:
    while True:
        if window_close_requested:
            break

        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.time() - start) * 1000)
        result = detector.detect_for_video(img, ts)

        raw_label = "none"
        confidence = 0.0
        if result.hand_landmarks:
            x_vec = normalize(result.hand_landmarks[0])
            proba = clf.predict_proba(x_vec)[0]
            idx = int(np.argmax(proba))
            raw_label = str(clf.classes_[idx])
            confidence = float(proba[idx])
            if confidence < CONFIDENCE_MIN:
                raw_label = "none"
            for lm in result.hand_landmarks[0]:
                x, y = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

        history.append(raw_label)
        if len(history) == WINDOW:
            vote_label, vote_count = Counter(history).most_common(1)[0]
            if (
                vote_label != "none"
                and vote_count >= VOTE_REQUIRED
                and time.time() - last_fired > COOLDOWN_SEC
            ):
                key = KEY_MAP[vote_label]
                kb.press(key)
                kb.release(key)
                last_fired = time.time()
                last_fired_label = vote_label
                print(f"FIRED: {vote_label} -> {key}")

        cv2.putText(frame, f"cam {CAM_INDEX} | raw: {raw_label} ({confidence:.2f})",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        if len(history) == WINDOW:
            v_label, v_count = Counter(history).most_common(1)[0]
            cv2.putText(frame, f"vote: {v_label} ({v_count}/{WINDOW})", (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        if last_fired_label:
            cooldown_left = max(0, COOLDOWN_SEC - (time.time() - last_fired))
            cv2.putText(frame, f"last: {last_fired_label}  cd:{cooldown_left:.1f}s",
                        (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)

        update_preview(frame)
        try:
            root.update()
        except tk.TclError:
            break

finally:
    cap.release()
    detector.close()
    try:
        root.destroy()
    except tk.TclError:
        pass