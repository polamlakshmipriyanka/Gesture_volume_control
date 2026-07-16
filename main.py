import cv2
import mediapipe as mp
import numpy as np
import math
import os
import time

# ---------------- Hand Setup ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# FPS
pTime = 0

# Smooth volume
prevVol = 0

def set_volume(percent):
    percent = int(percent)
    percent = max(0, min(100, percent))
    os.system(f"amixer set Master {percent}%")

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)

    # ---------------- FPS ----------------
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime

    # ---------------- Hand Detection ----------------
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    lmList = []

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

            for id, lm in enumerate(handLms.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append([id, cx, cy])

    # ---------------- Gesture Control ----------------
    if lmList:
        x1, y1 = lmList[4][1], lmList[4][2]   # Thumb
        x2, y2 = lmList[8][1], lmList[8][2]   # Index

        length = math.hypot(x2 - x1, y2 - y1)

        # ---------------- MUTE ----------------
        if length < 25:
            vol = 0
            cv2.putText(img, "MUTED", (200, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
        else:
            # ✅ FIXED CALIBRATION (REALISTIC RANGE)
            length = np.clip(length, 20, 180)
            vol = np.interp(length, [20, 180], [0, 100])
            vol = np.clip(vol, 0, 100)

        # ---------------- SMOOTHING ----------------
        smoothVol = prevVol + (vol - prevVol) / 4
        prevVol = smoothVol

        set_volume(smoothVol)

        # ---------------- UI ----------------
        cv2.circle(img, (x1, y1), 12, (0, 255, 0), -1)
        cv2.circle(img, (x2, y2), 12, (0, 255, 0), -1)
        cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Volume Bar
        volBar = np.interp(smoothVol, [0, 100], [400, 150])
        cv2.rectangle(img, (50, 150), (85, 400), (0, 255, 0), 2)
        cv2.rectangle(img, (50, int(volBar)), (85, 400), (0, 255, 0), -1)

        cv2.putText(img, f'{int(smoothVol)} %', (40, 430),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # ---------------- FPS ----------------
    cv2.putText(img, f'FPS: {int(fps)}', (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    # ---------------- SHOW ----------------
    cv2.imshow("Gesture Volume Control - FINAL STABLE", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()