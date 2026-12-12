
# Face Detection & Recognition System

A Python-based Computer Vision project that detects human faces from live webcam feeds and recognizes registered individuals using OpenCV and the LBPH (Local Binary Patterns Histograms) algorithm.

## Features

- Real-time face detection using OpenCV Haar Cascade.
- Detect multiple faces simultaneously.
- Face recognition using the LBPH algorithm.
- Register multiple people through image datasets.
- Display identity labels for recognized faces.
- Identify unregistered faces as "Unknown".
- Real-time bounding boxes around detected faces.
- Simple command-line interface to access all functionalities.

## Technologies Used

- Python
- OpenCV
- OpenCV Contrib
- NumPy
- Haar Cascade Classifier
- LBPH Face Recognizer

## Project Structure

```text
Face-Detection-Recognition/
│
├── dataset/
│   ├── Pranita/
│   └── Rahul/
│
├── models/
│   ├── face_model.yml
│   └── labels.json
│
├── face_detection.py
├── face_recognition.py
├── train.py
├── main.py
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/Face-Detection-Recognition.git
```

### 2. Navigate to the project directory

```bash
cd Face-Detection-Recognition
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate virtual environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## Dataset Preparation

Create a separate folder for each registered person inside the dataset directory.

Example:

```text
dataset/
├── Person_data/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── image3.jpg
│

```

- Add multiple clear face images for each person.
- Use images with different facial expressions and lighting conditions.
- Ensure that faces are clearly visible.
- Use images only with the individuals' consent.

## How to Run

### Step 1: Start the application

```bash
python main.py
```

### Step 2: Select an option

```text
================================
 FACE DETECTION & RECOGNITION
================================

1. Face Detection
2. Train Face Recognition Model
3. Face Recognition
4. Exit

Enter your choice:
```

### Step 3: Train the model

Select option 2 to train the model using registered face images.

The following files will be generated automatically:

```text
models/
├── face_model.yml
└── labels.json
```

### Step 4: Perform face recognition

Select option 3 to start real-time face recognition using your webcam.

Press Q to exit the webcam window.

## How It Works

1. The webcam captures live video frames.
2. Haar Cascade detects faces in each frame.
3. Detected faces are converted into grayscale images.
4. Face regions are resized to a standard dimension.
5. The LBPH recognizer compares the detected face against the trained model.
6. The system displays the registered person's name or "Unknown".

## Expected Output

| Condition | Output |
|---|---|
| Registered face | Person's name |
| Unregistered face | Unknown |
| No face detected | No bounding box |
| Multiple faces | Multiple bounding boxes |

## Future Improvements

- Build a graphical user interface using Streamlit or Tkinter.
- Add an option to register new users through the webcam.
- Improve recognition accuracy using deep learning embeddings.
- Add image upload functionality.
- Store registered user information in a database.
- Add attendance management functionality with consent.

## Limitations

- Recognition accuracy depends on image quality and lighting.
- Haar Cascade may miss faces under challenging conditions.
- LBPH is a basic recognition algorithm and may produce false matches.
- Recognition thresholds require testing and calibration.

## Privacy & Ethical Use

This project is developed for educational and learning purposes. Face images should only be collected and processed with appropriate consent. Dataset images should be stored securely and not shared without permission.

## Author

**Pranita Aeer**

GitHub: https://github.com/pranitaaeer

LinkedIn: https://www.linkedin.com/in/pranitaaeer/

---

If you find this project useful, consider giving the repository a star!
