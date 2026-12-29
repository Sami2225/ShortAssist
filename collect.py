import csv
import os
import time
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

CAM_INDEX = 10
MODEL_PATH = "hand_landmarker.task"
CSV_PATH = "data/gestures.csv"
SESSION_ID = "s1"
TARGET_PER_CLASS = 350

LABEL_KEYS = {
    ord("1"): "open_palm",
    ord("2"): "index_up",
    ord("3"): "two_finger",
    ord("4"): "pinch",
    ord("0"): "none"
}

def normalize(landmarks):
    pts = np.array([[lm.x, lm.y] for lm in landmarks])
    pts = pts - pts[0]
    scale = np.abs(pts).max() or 1.0
    return (pts / scale).flatten()

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
start = time.time()

os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
file_is_new = not os.path.exists(CSV_PATH)
csv_file = open(CSV_PATH, "a", newline="")
writer = csv.writer(csv_file)
if file_is_new:
    header = ["session_id", "label"] + [f"{c}{i}" for i in range(21) for c in ("x", "y")]
    writer.writerow(header)

current_label = None
collected = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    ts = int((time.time() - start) * 1000)
    result = detector.detect_for_video(img, ts)

    hand_detected = bool(result.hand_landmarks)

    if hand_detected:
        for hand in result.hand_landmarks:
            for lm in hand:
                x, y = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

    if current_label is not None and hand_detected and collected < TARGET_PER_CLASS:
        vec = normalize(result.hand_landmarks[0])
        writer.writerow([SESSION_ID, current_label] + vec.tolist())
        collected += 1
        if collected >= TARGET_PER_CLASS:
            print(f"Collected {TARGET_PER_CLASS} samples for '{current_label}'")
            current_label = None

    status = current_label if current_label else "idle"
    cv2.putText(frame, f"Label: {status}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"Collected: {collected}/{TARGET_PER_CLASS}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, "1=palm  2=up  3=two_fing  4=pinch  q=quit",
                (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    cv2.imshow("Collect", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break
    if key in LABEL_KEYS:
        current_label = LABEL_KEYS[key]
        collected = 0
        print(f"Recording '{current_label}'...")

csv_file.close()
cap.release()
cv2.destroyAllWindows()
detector.close()
print(f"Done. Data saved in {CSV_PATH}")