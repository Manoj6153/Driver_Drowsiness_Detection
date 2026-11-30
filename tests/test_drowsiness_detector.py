import unittest
from unittest.mock import patch

import numpy as np

from src.drowsiness_detector import DrowsinessMonitor, process_frame
from src.eye_detection import EyePrediction


class RecordingAlert:
    def __init__(self):
        self.play_count = 0

    def play(self):
        self.play_count += 1


class DrowsinessMonitorTests(unittest.TestCase):
    def test_alert_repeats_every_two_seconds_and_resets_after_open(self):
        monitor = DrowsinessMonitor(threshold_seconds=2.0)
        observations = [
            (0.0, True),
            (0.1, True),
            (0.2, True),
            (2.19, True),
            (2.2, True),
            (4.19, True),
            (4.2, True),
            (4.3, False),
            (4.4, False),
            (4.5, False),
            (4.6, True),
            (4.7, True),
            (4.8, True),
            (6.79, True),
            (6.8, True),
        ]

        alerts = [monitor.update(closed, now)[2] for now, closed in observations]

        self.assertEqual(
            alerts,
            [False, False, False, False, True, False, True,
             False, False, False, False, False, False, False, True],
        )
        self.assertEqual(monitor.alert_count, 3)

    def test_process_frame_plays_audio_for_each_repeated_alert(self):
        monitor = DrowsinessMonitor(threshold_seconds=2.0)
        alert = RecordingAlert()
        predictions = [
            EyePrediction((1, 1, 10, 10), "CLOSED", 0.0),
            EyePrediction((20, 1, 10, 10), "CLOSED", 0.0),
        ]
        timestamps = [0.0, 0.1, 0.2, 2.2, 4.2]

        with (
            patch("src.drowsiness_detector.predict_eyes", return_value=predictions),
            patch("src.drowsiness_detector.time.monotonic", side_effect=timestamps),
        ):
            for _ in timestamps:
                process_frame(
                    np.zeros((64, 64, 3), dtype=np.uint8),
                    model=None,
                    face_cascade=None,
                    eye_cascade=None,
                    monitor=monitor,
                    alert=alert,
                )

        self.assertEqual(alert.play_count, 2)


if __name__ == "__main__":
    unittest.main()
