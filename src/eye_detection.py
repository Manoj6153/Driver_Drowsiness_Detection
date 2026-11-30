"""Lightweight OpenCV face/eye detection and CNN inference helpers."""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import tensorflow as tf


class EyePrediction(NamedTuple):
    box: tuple[int, int, int, int]
    label: str
    open_probability: float


class EyeCascadePair(NamedTuple):
    left: cv2.CascadeClassifier
    right: cv2.CascadeClassifier


def load_cascades() -> tuple[cv2.CascadeClassifier, EyeCascadePair]:
    """Load OpenCV's bundled Haar cascades and fail clearly if unavailable."""
    base = Path(cv2.data.haarcascades)
    face = cv2.CascadeClassifier(str(base / "haarcascade_frontalface_default.xml"))
    eye = EyeCascadePair(
        cv2.CascadeClassifier(str(base / "haarcascade_lefteye_2splits.xml")),
        cv2.CascadeClassifier(str(base / "haarcascade_righteye_2splits.xml")),
    )
    if face.empty() or eye.left.empty() or eye.right.empty():
        raise RuntimeError("OpenCV Haar cascade files could not be loaded")
    return face, eye




def preprocess_eye(eye_bgr: np.ndarray) -> np.ndarray:
    """Convert a BGR eye crop to the grayscale RGB input used for training."""
    gray = cv2.cvtColor(eye_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64))
    rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
    return rgb.astype(np.float32) / 255.0




def find_eyes(
    frame: np.ndarray,
    face_cascade: cv2.CascadeClassifier,
    eye_cascades: EyeCascadePair,
) -> list[tuple[int, int, int, int]]:
    """Find stable bilateral eye crops within the largest detected face."""

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Enhance local contrast to improve detection in low-light conditions.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Detect the largest face.
    faces = face_cascade.detectMultiScale(
        enhanced,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(60, 60)
    )

    if len(faces) == 0:
        return []

    x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])

    # Search for eyes in the upper 60% of the enhanced face.
    upper_face = enhanced[y:y + int(h * 0.6), x:x + w]
    candidates = []
    for cascade in (eye_cascades.left, eye_cascades.right):
        candidates.extend(cascade.detectMultiScale(
            upper_face,
            scaleFactor=1.05,
            minNeighbors=2,
            minSize=(18, 18),
        ))

    eye_centers = []
    for expected_x in (0.32, 0.68):
        side = "left" if expected_x < 0.5 else "right"
        plausible = []
        for ex, ey, ew, eh in candidates:
            center_x = (ex + ew / 2) / w
            center_y = (ey + eh / 2) / h
            if (side == "left" and center_x >= 0.5) or (side == "right" and center_x <= 0.5):
                continue
            if not (0.1 <= ew / w <= 0.4 and 0.22 <= center_y <= 0.58):
                continue
            score = abs(center_x - expected_x) + abs(center_y - 0.4) * 0.5
            plausible.append((score, center_x, center_y))
        if plausible:
            _, center_x, center_y = min(plausible)
            eye_centers.append((center_x, center_y))
        else:
            eye_centers.append(None)

    if eye_centers[0] is None and eye_centers[1] is None:
        eye_centers = [(0.32, 0.4), (0.68, 0.4)]
    elif eye_centers[0] is None:
        eye_centers[0] = (1 - eye_centers[1][0], eye_centers[1][1])
    elif eye_centers[1] is None:
        eye_centers[1] = (1 - eye_centers[0][0], eye_centers[0][1])

    side_length = min(max(18, round(w * 0.22)), w, h)
    boxes = []
    for center_x, center_y in eye_centers:
        left = x + round(center_x * w - side_length / 2)
        top = y + round(center_y * h - side_length / 2)
        left = max(0, min(left, frame.shape[1] - side_length))
        top = max(0, min(top, frame.shape[0] - side_length))
        boxes.append((left, top, side_length, side_length))
    return boxes



def predict_eyes(frame: np.ndarray, model: tf.keras.Model, face_cascade, eye_cascade) -> list[EyePrediction]:
    boxes = find_eyes(frame, face_cascade, eye_cascade)
    if not boxes:
        return []
    batch = np.stack([preprocess_eye(frame[y:y + h, x:x + w]) for x, y, w, h in boxes])
    probabilities = model.predict(batch, verbose=0).ravel()
    return [EyePrediction(box, "OPEN" if p >= 0.5 else "CLOSED", float(p)) for box, p in zip(boxes, probabilities)]


def draw_predictions(frame: np.ndarray, predictions: list[EyePrediction]) -> np.ndarray:
    """Draw eye boxes and human-readable model outputs onto a BGR frame."""
    for (x, y, w, h), label, probability in predictions:
        color = (0, 180, 0) if label == "OPEN" else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, f"{label} ({probability:.2f})", (x, max(y - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame
