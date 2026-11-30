# Driver Drowsiness Detection Using CNN

An educational deep learning project that detects driver eye states using a Convolutional Neural Network (CNN). The system identifies whether detected eyes are open or closed and triggers an audio warning when the eyes remain closed for a continuous period.

This project is developed as an academic prototype and is not a certified automotive safety system.

## 1. Project Overview

Driver drowsiness can reduce concentration and increase the risk of road accidents. This project demonstrates a basic computer vision and deep learning approach to detecting signs of drowsiness.

The system:
- Captures video through a webcam.
- Detects the driver's face and eyes using OpenCV Haar Cascades.
- Classifies eye images as OPEN or CLOSED using a trained CNN.
- Uses 5-frame majority voting to reduce detection flickering.
- Tracks continuous eye-closure duration.
- Plays an alert when the selected closure threshold is reached, then repeats
  every 2 seconds until the eyes reopen.

## 2. Technologies Used

- Python 3.11
- TensorFlow and Keras
- OpenCV
- NumPy
- Matplotlib
- Pygame
- Streamlit

## 3. Project Structure

```text
Driver-Drowsiness-Detection/
│
├── app.py
├── README.md
├── requirements.txt
│
├── assets/
│   └── alert.wav
│
├── dataset/
│   ├── open/
│   └── closed/
│
├── models/
│   └── drowsiness_model.keras
│
├── outputs/
│   ├── accuracy.png
│   ├── loss.png
│   ├── class_distribution.png
│   ├── sample_images.png
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   └── metrics.json
│
├── notebooks/
│
└── src/
    ├── __init__.py
    ├── data.py
    ├── prepare_mrl_dataset.py
    ├── train_model.py
    ├── evaluate_model.py
    ├── eye_detection.py
    └── drowsiness_detector.py
```

## Setup (macOS and Windows)

Use Python 3.11. Open a terminal in the project folder (the folder containing
`app.py` and `requirements.txt`).

### macOS

If Python 3.11 is not installed, install it with Homebrew:

```bash
brew install python@3.11
```

Create a virtual environment, install the dependencies, and start the app:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

### Windows (PowerShell)

Install Python 3.11 from [python.org](https://www.python.org/downloads/) if it
is not already installed. Then open PowerShell in the project folder and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

If PowerShell prevents environment activation, run the environment's Python
directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

When Streamlit starts, open the local URL shown in the terminal and allow
camera access in the browser. The trained model must be present at
`models/drowsiness_model.keras`; the webcam app does not require the training
dataset.

## 4. Dataset

The project uses the MRL Eye Dataset.

Dataset source: https://mrl.cs.vsb.cz/eyedataset.html

The dataset contains eye images categorized into open and closed states.

After preparing the dataset, the folder structure is:

```text
dataset/
├── open/
└── closed/
```

The prepared dataset contains:

- Open-eye images: 42,952
- Closed-eye images: 41,946
- Total images: 84,898

MRL-style filenames are split by subject so the same person cannot appear in
training, validation, and testing. Other dataset filenames use a stratified
image-level split.

## 5. Deep Learning Model

A Convolutional Neural Network (CNN) is used to classify eye images.

Eye images are converted to grayscale, represented as three identical channels,
resized to 64 × 64 pixels, and normalized to values between 0 and 1 during both
training and inference.

The model includes:
- Random flips, rotations, translations, zoom, and contrast augmentation during training
- Convolutional layers
- ReLU activation
- Max pooling layers
- Flatten layer
- Dense layer with 128 neurons
- Dropout layer
- Sigmoid output layer

The model uses binary cross-entropy as its loss function and Adam as its optimizer.
Previously reported image-level metrics do not measure performance on unseen
subjects; rerun training and evaluation to generate subject-held-out metrics.

The trained model is saved as:

`models/drowsiness_model.keras`

## 6. Model Training

Activate the virtual environment and run:

```bash
source .venv/bin/activate
```

Train the model using:

```bash
python -m src.train_model --dataset dataset --model-out models/drowsiness_model.keras --output-dir outputs --epochs 10 --batch-size 32
```

Training generates the model and visualizations such as accuracy and loss graphs.
If validation accuracy does not beat the majority-class baseline, training stops
without overwriting the model file.

## 7. Model Evaluation

Run:

```bash
python -m src.evaluate_model --dataset dataset --model models/drowsiness_model.keras --output-dir outputs --batch-size 32
```

The evaluation generates:
- Test metrics in `metrics.json`
- Classification report
- Confusion matrix

### Previous Image-Level Evaluation

| Metric | Result |
|---|---:|
| Test Accuracy | 98.72% |
| Open-eye Precision | 98.31% |
| Open-eye Recall | 99.18% |
| Open-eye F1-score | 98.74% |

These historical results used an image-level split that allowed the same
subjects in training and testing. They are not a measure of performance on
unseen people. Rerun training and evaluation to generate subject-held-out
metrics.

## 8. Running the Application

### Option A: Live Webcam Detection

Run:

```bash
python -m src.drowsiness_detector --model models/drowsiness_model.keras --source 0 --threshold 2
```

The webcam window displays the detected eye state.

Press `q` to exit.

### Option B: Streamlit Interface

Run:

```bash
streamlit run app.py
```

The Streamlit interface provides the application's supported image/video interaction features.

## 9. Drowsiness Detection Logic

The system follows these steps:

1. Capture a webcam frame.
2. Detect the face using Haar Cascade.
3. Locate the eye regions.
4. Resize and normalize the eye images.
5. Predict whether the eyes are open or closed.
6. Apply 5-frame majority voting to reduce flickering.
7. Track continuous closed-eye duration.
8. Play an audio alert when the selected threshold is reached, then repeat it
   every 2 seconds until the eyes reopen.

The timer resets when the smoothed eye state returns to open.

## 10. Limitations

- Haar Cascade detection can be affected by lighting and head position.
- Eye detection may fluctuate when the face is not clearly visible.
- The model classifies eye images rather than directly measuring a driver's fatigue.
- The project is an academic prototype, not a certified safety system.

## 11. Future Improvements

- Use more advanced face and eye detection methods.
- Improve detection under different lighting conditions.
- Add head-pose and yawning detection.
- Test with more diverse real-world video data.
- Improve performance and responsiveness.

## 12. Conclusion

This project demonstrates how deep learning and computer vision can be combined to build a basic driver drowsiness detection system. A CNN classifies eye states, while OpenCV handles eye detection and a timer-based mechanism triggers an audio warning when prolonged eye closure is detected.