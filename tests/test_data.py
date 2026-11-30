import unittest
from pathlib import Path

import numpy as np

from src.data import split_samples


class SplitSamplesTests(unittest.TestCase):
    def test_mrl_subjects_do_not_cross_splits(self):
        paths = []
        labels = []
        for subject in range(1, 21):
            for label, eye_state in ((0, "closed"), (1, "open")):
                for image_index in range(10):
                    paths.append(
                        f"dataset/{eye_state}/s{subject:04d}_s{subject:04d}_{image_index:05d}.png"
                    )
                    labels.append(label)

        splits = split_samples(paths, np.asarray(labels, dtype=np.int32))
        subject_sets = {
            name: {Path(path).name.split("_")[0] for path in split_paths}
            for name, (split_paths, _) in splits.items()
        }

        self.assertTrue(subject_sets["train"].isdisjoint(subject_sets["validation"]))
        self.assertTrue(subject_sets["train"].isdisjoint(subject_sets["test"]))
        self.assertTrue(subject_sets["validation"].isdisjoint(subject_sets["test"]))
        for _, (_, split_labels) in splits.items():
            self.assertEqual(set(np.unique(split_labels)), {0, 1})


if __name__ == "__main__":
    unittest.main()
