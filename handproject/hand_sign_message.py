import cv2
import mediapipe as mp
from gtts import gTTS
from playsound import playsound
import os
import threading
import time

# Initialize MediaPipe3q
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Gesture map
gesture_map = {
    (0, 0, 0, 0, 0): "Hello",
    (0, 1, 0, 0, 0): "Hi",
    (0, 1, 1, 0, 0): "Yes",
    (0, 1, 1, 1, 0): "No",
    (0, 1, 1, 1, 1): "Thank You",
    (1, 1, 1, 1, 1): "Goodbye",
    (1, 1, 0, 0, 0): "I am fine",
    (1, 0, 0, 0, 1): "Call me",
    (0, 0, 1, 1, 1): "Stop",
    (1, 0, 1, 0, 1): "Peace",
    (0, 1, 1, 0, 1): "Welcome",
    (1, 0, 1, 1, 0): "Let's go",
    (0, 1, 0, 1, 0): "Wait",
    (1, 0, 0, 1, 1): "Okay",
    (1, 0, 1, 0, 0): "Good Job"
}

# Speak using gTTS + playsound
def speak_text(text):
    def _speak():
        try:
            filename = "voice_temp.mp3"
            print(f"[VOICE] Generating voice for: {text}")
            tts = gTTS(text=text, lang='en')
            tts.save(filename)
            playsound(filename)
            os.remove(filename)
        except Exception as e:
            print("[Voice ERROR]:", e)

    threading.Thread(target=_speak, daemon=True).start()

# Detect finger status and Keras 
def get_finger_status(hand_landmarks):
    tip_ids = [4, 8, 12, 16, 20]
    pip_ids = [3, 6, 10, 14, 18]
    status = []

    # Thumb
    if hand_landmarks.landmark[tip_ids[0]].x < hand_landmarks.landmark[pip_ids[0]].x:
        status.append(1)
    else:
        status.append(0)

    # Other fingers
    for tip, pip in zip(tip_ids[1:], pip_ids[1:]):
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
            status.append(1)
        else:
            status.append(0)

    return tuple(status)

# Webcam #opencv for camera opening module 
cap = cv2.VideoCapture(0)
cv2.namedWindow("Hand Sign Voice Assistant")
last_message = ""
last_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    message = "No Hand Detected"

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            fingers = get_finger_status(hand_landmarks)

            if fingers in gesture_map:
                message = gesture_map[fingers]
                if message != last_message or (time.time() - last_time) > 3:
                    speak_text(message)
                    last_message = message
                    last_time = time.time()

    color = (0, 255, 0) if message != "No Hand Detected" else (0, 0, 255)
    cv2.putText(frame, message, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
    cv2.imshow("Hand Sign Voice Assistant", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()