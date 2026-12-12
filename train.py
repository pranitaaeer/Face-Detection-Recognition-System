
import cv2
import os
import json
import numpy as np

DATASET_PATH = "dataset"
MODEL_PATH = "models/face_model.yml"
LABELS_PATH = "models/labels.json"

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def train_model():

    faces = []
    labels = []
    label_names = {}

    label_id = 0

    if not os.path.exists(DATASET_PATH):
        print("Dataset folder not found!")
        return

    for person_name in os.listdir(DATASET_PATH):

        person_path = os.path.join(DATASET_PATH, person_name)

        if not os.path.isdir(person_path):
            continue

        print(f"Processing: {person_name}")

        label_names[label_id] = person_name

        for image_name in os.listdir(person_path):

            image_path = os.path.join(person_path, image_name)

            image = cv2.imread(image_path)

            if image is None:
                continue

            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

            detected_faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(50, 50)
            )

            if len(detected_faces) == 0:
                print(f"No face found in {image_name}")
                continue

            # Use the largest detected face
            x, y, w, h = max(
                detected_faces,
                key=lambda box: box[2] * box[3]
            )

            face = gray[y:y+h, x:x+w]

            face = cv2.resize(face, (200, 200))

            faces.append(face)
            labels.append(label_id)

        label_id += 1

    if len(faces) == 0:
        print("No valid face images found!")
        return

    # Create LBPH recognizer
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    # Train model
    recognizer.train(
        faces,
        np.array(labels, dtype=np.int32)
    )

    # Create models directory
    os.makedirs("models", exist_ok=True)

    # Save trained model
    recognizer.save(MODEL_PATH)

    # Save person labels
    with open(LABELS_PATH, "w") as file:
        json.dump(label_names, file)

    print("\nTraining completed successfully!")
    print("Total face samples:", len(faces))
    print("Registered people:", len(label_names))


if __name__ == "__main__":
    train_model()
