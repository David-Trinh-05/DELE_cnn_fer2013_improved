"""Real-time facial emotion recognition from a webcam, using the CNN trained in my_project.ipynb."""
import argparse
import sys
from pathlib import Path

import cv2
import keras
import numpy as np

# Same order as the training folders (image_dataset_from_directory sorts class folders alphabetically).
EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
DEFAULT_MODEL = Path(__file__).resolve().parent / "cnn_fer2013_improved"
WINDOW = "Emotion Recognition"
IMG_SIZE = (48, 48)


def preprocess(gray, box):
    """Crop a face box from a grayscale frame and prepare it exactly like the training data."""
    x, y, w, h = box
    face = cv2.resize(gray[y:y + h, x:x + w], IMG_SIZE)
    return face.astype("float32")[..., None] / 255.0


def predict(model, faces):
    """Probabilities with shape (n_faces, n_classes) for a batch of preprocessed faces."""
    outputs = model(np.stack(faces))
    return next(iter(outputs.values())).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="SavedModel directory (default: %(default)s)")
    parser.add_argument("--camera", default="0", help="camera index or video file path (default: 0)")
    args = parser.parse_args()

    try:
        model = keras.layers.TFSMLayer(str(args.model), call_endpoint="serving_default")
    except Exception as e:
        sys.exit(f"❌ Failed to load SavedModel from {args.model}: {e}")
    print("✅ Model loaded:", args.model)

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if face_cascade.empty():
        sys.exit("❌ Haar cascade not found")

    source = int(args.camera) if args.camera.isdigit() else args.camera
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"❌ Cannot open camera/video: {args.camera}")
    print("📷 Running — press Q or Esc to quit")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("⚠️ No more frames from camera/video")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(40, 40))

            if len(faces):
                probs = predict(model, [preprocess(gray, box) for box in faces])  # one model call per frame
                for (x, y, w, h), p in zip(faces, probs):
                    label = f"{EMOTION_LABELS[p.argmax()]} ({p.max():.2f})"
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(frame, label, (x, max(y - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print("🛑 Camera closed")


if __name__ == "__main__":
    main()
