"""Dataset discovery, splitting, and tf.data pipeline helpers."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
CLASS_ALIASES = {
    "closed": {"closed", "close", "closed_eyes", "closedeyes", "0"},
    "open": {"open", "opened", "open_eyes", "openeyes", "1"},
}


def _group_partition(
    indices: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    test_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Choose a deterministic group split closest to the requested sample ratio."""
    overall_open_rate = float(labels[indices].mean())
    splitter = GroupShuffleSplit(n_splits=128, test_size=test_size, random_state=random_state)
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for train_relative, test_relative in splitter.split(
        indices, labels[indices], groups[indices]
    ):
        train_indices = indices[train_relative]
        test_indices = indices[test_relative]
        score = abs(len(test_indices) / len(indices) - test_size)
        score += abs(float(labels[train_indices].mean()) - overall_open_rate)
        score += abs(float(labels[test_indices].mean()) - overall_open_rate)
        if best is None or score < best[0]:
            best = (score, train_indices, test_indices)
    if best is None:
        raise ValueError("Could not create subject-wise dataset splits")
    return best[1], best[2]


def _normalise(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def discover_samples(dataset_dir: str | Path) -> tuple[list[str], np.ndarray]:
    """Return image paths and labels (closed=0, open=1) from class folders.

    The dataset directory may contain extra folders/files. Only folders whose
    names match a documented eye-state alias are used.
    """
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    paths: list[str] = []
    labels: list[int] = []
    found: set[str] = set()
    for folder in sorted((p for p in root.rglob("*") if p.is_dir()), key=str):
        key = _normalise(folder.name)
        label = next((name for name, aliases in CLASS_ALIASES.items() if key in aliases), None)
        if label is None:
            continue
        images = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        for image in images:
            paths.append(str(image))
            labels.append(1 if label == "open" else 0)
        if images:
            found.add(label)

    if found != {"open", "closed"}:
        raise ValueError(
            "Could not find non-empty open and closed class folders below "
            f"{root}. Use names such as dataset/open and dataset/closed."
        )
    return paths, np.asarray(labels, dtype=np.int32)


def split_samples(
    paths: Iterable[str], labels: np.ndarray, validation_size: float = 0.15,
    test_size: float = 0.15, random_state: int = 42,
) -> dict[str, tuple[list[str], np.ndarray]]:
    """Make reproducible splits, holding out MRL subjects when filenames allow."""
    paths = list(paths)
    if validation_size <= 0 or test_size <= 0 or validation_size + test_size >= 1:
        raise ValueError("validation_size and test_size must be positive and sum to less than 1")

    subject_ids = [
        match.group(1).lower() if (match := re.match(r"(s\d{4})_", Path(path).name, re.IGNORECASE)) else None
        for path in paths
    ]
    if all(subject_ids):
        groups = np.asarray(subject_ids)
        all_indices = np.arange(len(paths))
        train_indices, remaining_indices = _group_partition(
            all_indices,
            labels,
            groups,
            validation_size + test_size,
            random_state,
        )
        validation_indices, test_indices = _group_partition(
            remaining_indices,
            labels,
            groups,
            test_size / (validation_size + test_size),
            random_state + 1,
        )
        if any(len(np.unique(labels[indices])) < 2 for indices in (
            train_indices, validation_indices, test_indices
        )):
            raise ValueError("Subject-wise split must contain both eye-state classes in each split")
        return {
            "train": ([paths[i] for i in train_indices], labels[train_indices]),
            "validation": ([paths[i] for i in validation_indices], labels[validation_indices]),
            "test": ([paths[i] for i in test_indices], labels[test_indices]),
        }

    train_paths, temp_paths, train_y, temp_y = train_test_split(
        paths, labels, test_size=validation_size + test_size, stratify=labels,
        random_state=random_state,
    )
    validation_fraction = validation_size / (validation_size + test_size)
    val_paths, test_paths, val_y, test_y = train_test_split(
        temp_paths, temp_y, test_size=1 - validation_fraction, stratify=temp_y,
        random_state=random_state,
    )
    return {"train": (train_paths, train_y), "validation": (val_paths, val_y), "test": (test_paths, test_y)}


def make_dataset(paths: list[str], labels: np.ndarray, batch_size: int = 32, training: bool = False):
    """Create a normalized 64x64 RGB TensorFlow dataset."""
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(min(len(paths), 2048), seed=42, reshuffle_each_iteration=True)

    def load(path, label):
        image = tf.io.read_file(path)
        image = tf.io.decode_image(image, channels=1, expand_animations=False)
        image.set_shape([None, None, 1])
        image = tf.image.resize(image, (64, 64))
        image = tf.image.grayscale_to_rgb(image)
        image = tf.cast(image, tf.float32) / 255.0
        return image, tf.cast(label, tf.float32)

    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)
