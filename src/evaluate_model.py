"""Evaluate a trained model using the same deterministic test split as training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, precision_recall_fscore_support

from src.data import discover_samples, make_dataset, split_samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--model", default="models/drowsiness_model.keras")
    parser.add_argument("--output-dir", default="models/evaluation")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    paths, labels = discover_samples(args.dataset)
    test_paths, test_y = split_samples(paths, labels)["test"]
    test_ds = make_dataset(test_paths, test_y, args.batch_size)
    model = tf.keras.models.load_model(args.model)
    loss, accuracy = model.evaluate(test_ds, verbose=0)
    probabilities = model.predict(test_ds, verbose=0).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(test_y, predictions, average="binary", zero_division=0)
    report = classification_report(test_y, predictions, target_names=["Closed", "Open"], zero_division=0)
    metrics = {"test_loss": float(loss), "test_accuracy": float(accuracy), "precision_open": float(precision), "recall_open": float(recall), "f1_open": float(f1)}

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "metrics.json").open("w") as file:
        json.dump(metrics, file, indent=2)
    (out / "classification_report.txt").write_text(report)
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(test_y, predictions, display_labels=["Closed", "Open"], cmap="Blues", ax=ax)
    ax.set_title("Test confusion matrix")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    print(json.dumps(metrics, indent=2))
    print("\nClassification report:\n" + report)
    print(f"Evaluation files saved to {out}")


if __name__ == "__main__":
    main()
