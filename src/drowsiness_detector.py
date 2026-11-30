"""Rule-based drowsiness monitoring for webcam and video input."""
from __future__ import annotations

import argparse
import time
import wave
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from src.eye_detection import draw_predictions, load_cascades, predict_eyes

ALERT_REPEAT_SECONDS = 2.0


def ensure_alert_wav(path: str | Path) -> Path:
    """Create a short warning tone when no user-provided alert WAV exists."""
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    sample_rate, seconds, frequency = 22050, 0.45, 880
    samples = (0.35 * 32767 * np.sin(2 * np.pi * frequency * np.arange(int(sample_rate * seconds)) / sample_rate)).astype(np.int16)
    with wave.open(str(path), "wb") as sound:
        sound.setnchannels(1)
        sound.setsampwidth(2)
        sound.setframerate(sample_rate)
        sound.writeframes(samples.tobytes())
    return path


class AlertPlayer:
    """Best-effort non-overlapping alert playback; detection still works without audio."""
    def __init__(self, wav_path: str | Path):
        self.available = False
        try:
            import pygame
            self.pygame = pygame
            pygame.mixer.init()
            pygame.mixer.music.load(str(ensure_alert_wav(wav_path)))
            self.available = True
        except Exception as error:  # Audio devices are commonly unavailable on servers.
            print(f"Audio warning unavailable: {error}")

    def play(self) -> None:
        if self.available and not self.pygame.mixer.music.get_busy():
            self.pygame.mixer.music.play()


class DrowsinessMonitor:
    """Track closed-eye duration and repeat alerts while closure continues."""

    def __init__(self, threshold_seconds: float = 2.0):
        from collections import deque

        self.threshold_seconds = threshold_seconds
        self.closed_since: float | None = None
        self.last_alert_at: float | None = None
        self.alerted = False
        self.alert_count = 0
        self.eye_states = deque(maxlen=5)

    def update(self, eyes_closed: bool, now: float | None = None) -> tuple[str, float, bool]:
        now = time.monotonic() if now is None else now

        self.eye_states.append(eyes_closed)
        stable_closed = sum(self.eye_states) >= 3

        if not stable_closed:
            self.closed_since, self.alerted = None, False
            self.last_alert_at = None
            return "NORMAL", 0.0, False

        if self.closed_since is None:
            self.closed_since = now

        duration = now - self.closed_since
        warning = duration >= self.threshold_seconds
        alert_due = (
            warning
            and (
                self.last_alert_at is None
                or now - self.last_alert_at >= ALERT_REPEAT_SECONDS
            )
        )

        if warning:
            self.alerted = True
        if alert_due:
            self.last_alert_at = now
            self.alert_count += 1

        return ("DROWSINESS DETECTED" if warning else "EYES CLOSED"), duration, alert_due

def process_frame(frame: np.ndarray, model, face_cascade, eye_cascade, monitor: DrowsinessMonitor, alert: AlertPlayer | None = None):
    """Annotate one frame and return it with its current status."""
    predictions = predict_eyes(frame, model, face_cascade, eye_cascade)
    annotated = draw_predictions(frame.copy(), predictions)
    if predictions:
        # Treat the driver as closed only when each detected eye is classified closed.
        status, duration, alert_due = monitor.update(all(p.label == "CLOSED" for p in predictions))
        if alert_due and alert:
            alert.play()
        color = (0, 0, 255) if status == "DROWSINESS DETECTED" else (0, 190, 0)
        message = f"{status} | {duration:.1f}s" if status != "NORMAL" else status
    else:
        status, message, color = "NO EYES DETECTED", "NO EYES DETECTED", (0, 165, 255)
    cv2.putText(annotated, message, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return annotated, status


def run_desktop(model_path: str, source: int | str = 0, threshold_seconds: float = 2.0, alert_path: str = "assets/alert.wav") -> None:
    """Run the OpenCV desktop alternative; press q to quit."""
    model = tf.keras.models.load_model(model_path)
    face_cascade, eye_cascade = load_cascades()
    alert = AlertPlayer(alert_path)
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    monitor = DrowsinessMonitor(threshold_seconds)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            annotated, _ = process_frame(frame, model, face_cascade, eye_cascade, monitor, alert)
            cv2.imshow("Driver Drowsiness Detection — press q to quit", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run desktop drowsiness detection")
    parser.add_argument("--model", default="models/drowsiness_model.keras")
    parser.add_argument("--source", default="0", help="Camera number (e.g. 0) or video path")
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--alert", default="assets/alert.wav")
    args = parser.parse_args()
    source: int | str = int(args.source) if args.source.isdigit() else args.source
    run_desktop(args.model, source, args.threshold, args.alert)


if __name__ == "__main__":
    main()
