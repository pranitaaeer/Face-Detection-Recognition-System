
import cv2
import json
import os


MODEL_PATH = "models/face_model.yml"
LABELS_PATH = "models/labels.json"

# Lower confidence is a better match.
# This is an initial threshold; tune it using your dataset.
CONFIDENCE_THRESHOLD = 70


def run_recognition():

    if not os.path.exists(MODEL_PATH):
        print("Model not found! Please train first.")
        return

    if not os.path.exists(LABELS_PATH):
        print("Labels not found! Please train first.")
        return

    # Load face recognizer
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    # Load registered names
    with open(LABELS_PATH, "r") as file:
        labels = json.load(file)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot access webcam!")
        return

    print("Face Recognition Started. Press Q to exit.")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50)
        )

        for (x, y, w, h) in faces:

            face = gray[y:y+h, x:x+w]

            face = cv2.resize(face, (200, 200))

            label_id, confidence = recognizer.predict(face)

            if (
                confidence < CONFIDENCE_THRESHOLD
                and str(label_id) in labels
            ):

                name = labels[str(label_id)]
                color = (0, 255, 0)

            else:

                name = "Unknown"
                color = (0, 0, 255)

            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                color,
                2
            )

            cv2.putText(
                frame,
                f"{name} ({confidence:.1f})",
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

        cv2.imshow("Face Recognition System", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_recognition()
