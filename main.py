import cv2
import numpy as np
import tensorflow as tf
import keras
import sys

# ===============================
# LOAD SAVEDMODEL WITH TFSMLayer
# ===============================
MODEL_PATH = r"D:/download/DELE PJ/cnn_fer2013_improved"

try:
    tfsm_layer = keras.layers.TFSMLayer(
        MODEL_PATH,
        call_endpoint="serving_default"
    )
    print("✅ SavedModel loaded via TFSMLayer")
except Exception as e:
    print("❌ Failed to load SavedModel")
    print(e)
    sys.exit(1)

# ===============================
# EMOTION LABELS (PHẢI ĐÚNG)
# ===============================
emotion_labels = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

# ===============================
# FACE DETECTOR
# ===============================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    print("❌ Haar cascade not found")
    sys.exit(1)

# ===============================
# CAMERA
# ===============================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot open camera")
    sys.exit(1)

print("📷 Camera running — press Q to quit")

# ===============================
# MAIN LOOP
# ===============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(40, 40)
    )

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]

        try:
            face = cv2.resize(face, (48, 48))
        except Exception:
            continue

        face = face.astype("float32") / 255.0
        face = face.reshape(1, 48, 48, 1)

        # 🔥 INFERENCE QUA TFSMLayer
        preds_dict = tfsm_layer(face)

# Lấy tensor đầu ra (key đầu tiên)
        preds = list(preds_dict.values())[0].numpy()


        emotion = emotion_labels[np.argmax(preds)]
        confidence = np.max(preds)

        label = f"{emotion} ({confidence:.2f})"

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow("Emotion Recognition", frame)

    if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
        break

# ===============================
# CLEANUP
# ===============================
cap.release()
cv2.destroyAllWindows()
print("🛑 Camera closed")
