import unittest

import numpy as np

from src.eye_detection import EyeCascadePair, find_eyes, preprocess_eye


class FakeCascade:
    def __init__(self, detections):
        self.detections = np.asarray(detections, dtype=np.int32)

    def detectMultiScale(self, *_, **__):
        return self.detections


class PreprocessEyeTests(unittest.TestCase):
    def test_color_eye_crop_matches_grayscale_model_input(self):
        eye = np.zeros((80, 100, 3), dtype=np.uint8)
        eye[:, :, 0] = 220
        eye[:, :, 1] = 80
        eye[:, :, 2] = 30

        processed = preprocess_eye(eye)

        self.assertEqual(processed.shape, (64, 64, 3))
        self.assertEqual(processed.dtype, np.float32)
        self.assertTrue(np.all((processed >= 0.0) & (processed <= 1.0)))
        np.testing.assert_array_equal(processed[:, :, 0], processed[:, :, 1])
        np.testing.assert_array_equal(processed[:, :, 1], processed[:, :, 2])

    def test_one_detected_eye_produces_a_mirrored_pair(self):
        face = FakeCascade([(50, 40, 200, 200)])
        left_eye = FakeCascade([(40, 60, 44, 40)])
        right_eye = FakeCascade([])

        boxes = find_eyes(
            np.zeros((300, 300, 3), dtype=np.uint8),
            face,
            EyeCascadePair(left_eye, right_eye),
        )

        self.assertEqual(len(boxes), 2)
        first_center = boxes[0][0] + boxes[0][2] / 2
        second_center = boxes[1][0] + boxes[1][2] / 2
        self.assertAlmostEqual(first_center + second_center, 300)
        self.assertEqual(boxes[0][2], boxes[1][2])


if __name__ == "__main__":
    unittest.main()
