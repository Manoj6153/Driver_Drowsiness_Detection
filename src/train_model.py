"""Train the CNN eye-state classifier on folders of open/closed eye images."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.data import discover_samples, make_dataset, split_samples


def build_model() -> tf.keras.Model:
    """Build the small CNN specified for this project."""
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(64, 64, 3)),
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.03, fill_mode="reflect"),
        tf.keras.layers.RandomTranslation(0.04, 0.04, fill_mode="reflect"),
        tf.keras.layers.RandomZoom(0.08, fill_mode="reflect"),
        tf.keras.layers.RandomContrast(0.2),
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def save_dataset_figures(paths: list[str], labels: np.ndarray, output_dir: Path) -> None:
    """Save reproducible class-distribution and sample-image figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = [int(np.sum(labels == 0)), int(np.sum(labels == 1))]
    plt.figure(figsize=(5, 4))
    plt.bar(["Closed", "Open"], counts, color=["#d9534f", "#5cb85c"])
    plt.ylabel("Images")
    plt.title("Class distribution")
    for i, count in enumerate(counts):
        plt.text(i, count, str(count), ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png", dpi=150)
    plt.close()

    chosen = list(range(min(8, len(paths))))
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for ax, index in zip(axes.ravel(), chosen):
        image = plt.imread(paths[index])
        ax.imshow(image)
        ax.set_title("Open" if labels[index] else "Closed")
        ax.axis("off")
    for ax in axes.ravel()[len(chosen):]:
        ax.axis("off")
    fig.suptitle("Dataset samples")
    fig.tight_layout()
    fig.savefig(output_dir / "sample_images.png", dpi=150)
    plt.close(fig)


def save_history(history: tf.keras.callbacks.History, output_dir: Path) -> None:
    for metric, title, filename in [
        ("accuracy", "Training and validation accuracy", "accuracy.png"),
        ("loss", "Training and validation loss", "loss.png"),
    ]:
        plt.figure(figsize=(7, 4))
        plt.plot(history.history[metric], label=f"Training {metric}")
        plt.plot(history.history[f"val_{metric}"], label=f"Validation {metric}")
        plt.xlabel("Epoch")
        plt.ylabel(metric.capitalize())
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=150)
        plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="dataset", help="Folder containing open/ and closed/ images")
    parser.add_argument("--model-out", default="models/drowsiness_model.keras")
    parser.add_argument("--output-dir", default="models/training_outputs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(42)
    paths, labels = discover_samples(args.dataset)
    splits = split_samples(paths, labels)
    out = Path(args.output_dir)
    save_dataset_figures(paths, labels, out)
    print(f"Loaded {len(paths)} images: closed={int((labels == 0).sum())}, open={int((labels == 1).sum())}")
    print("Split sizes:", {name: len(values[0]) for name, values in splits.items()})

    train_ds = make_dataset(*splits["train"], args.batch_size, training=True)
    val_ds = make_dataset(*splits["validation"], args.batch_size)
    model = build_model()
    model.summary()
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)]
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    validation_labels = splits["validation"][1]
    majority_baseline = max(
        float(np.mean(validation_labels == 0)),
        float(np.mean(validation_labels == 1)),
    )
    best_validation_accuracy = max(history.history["val_accuracy"])
    if best_validation_accuracy <= majority_baseline:
        raise RuntimeError(
            "Validation accuracy did not beat the majority-class baseline; "
            "the model was not saved."
        )
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model_out)
    save_history(history, out)
    print(f"Saved model to {args.model_out}")
    print(f"Saved training figures to {out}")


if __name__ == "__main__":
    main()
