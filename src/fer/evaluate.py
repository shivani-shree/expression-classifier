"""Evaluate the trained model on the held-out test split (PrivateTest).

Run:  python -m fer.evaluate
Writes: outputs/metrics.json, outputs/classification_report.txt,
        outputs/confusion_matrix.png

The test split was never used for training or for choosing the best epoch,
so these numbers are the honest estimate of performance on FER-2013 images.
They say nothing about how well the model works on other kinds of photos.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")  # draw straight to a file; no window needed
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from fer import config
from fer.data import load_splits, make_loaders
from fer.model import load_model
from fer.train import majority_baseline


@torch.no_grad()  # no learning here, so skip gradient bookkeeping
def predict_probs(model, loader, device):
    """Return (probabilities, true labels) for every image in the loader."""
    all_probs, all_labels = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        # softmax turns the 7 raw scores into percentages that add up to 100%
        all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


def save_confusion_matrix_plot(cm: np.ndarray, path) -> None:
    # Each row is divided by its total so rare classes (disgust) are readable;
    # the raw counts are printed in brackets.
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    names = config.CLASS_NAMES
    n = len(names)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), labels=names, rotation=45, ha="right")
    ax.set_yticks(range(n), labels=names)
    ax.set_xlabel("Predicted expression")
    ax.set_ylabel("Dataset label")
    ax.set_title("Confusion matrix (test split)\neach row sums to 100%; counts in brackets")
    for i in range(n):
        for j in range(n):
            color = "white" if norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{norm[i, j]:.0%}\n({cm[i, j]})",
                    ha="center", va="center", color=color, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, label="share of row")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        model = load_model(device=device)
        splits = load_splits()
    except (FileNotFoundError, ValueError) as err:
        raise SystemExit(str(err))

    test_loader = make_loaders({"test": splits["test"]})["test"]
    probs, labels = predict_probs(model, test_loader, device)
    preds = probs.argmax(axis=1)
    confidence = probs.max(axis=1)

    idx = list(range(config.NUM_CLASSES))
    accuracy = accuracy_score(labels, preds)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=idx, average=None, zero_division=0
    )
    cm = confusion_matrix(labels, preds, labels=idx)
    report = classification_report(
        labels, preds, labels=idx, target_names=config.CLASS_NAMES,
        digits=3, zero_division=0,
    )
    baseline = majority_baseline(splits)

    # How good is the model when it is confident? This is what the demos'
    # "uncertain" threshold trades off: fewer answers, but more reliable ones.
    confident = confidence >= config.CONFIDENCE_THRESHOLD
    coverage = float(confident.mean())
    confident_acc = (
        float(accuracy_score(labels[confident], preds[confident])) if confident.any() else None
    )

    metrics = {
        "split": "test (PrivateTest)",
        "num_images": int(len(labels)),
        "accuracy": float(accuracy),
        "majority_baseline_accuracy": baseline["test_accuracy"],
        "majority_baseline_class": baseline["class"],
        "balanced_accuracy": float(recall.mean()),  # mean of per-class recall
        "macro_f1": float(f1.mean()),
        "confidence_threshold": config.CONFIDENCE_THRESHOLD,
        "share_of_images_at_or_above_threshold": coverage,
        "accuracy_at_or_above_threshold": confident_acc,
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(config.CLASS_NAMES)
        },
        "confusion_matrix": {
            "rows_are": "dataset label",
            "columns_are": "predicted expression",
            "class_order": config.CLASS_NAMES,
            "counts": cm.tolist(),
        },
    }

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    header = (
        "Facial-expression classification on the FER-2013 test split.\n"
        "These scores compare predictions with the dataset's expression labels.\n"
        "They do not measure anyone's real feelings.\n\n"
        f"Accuracy: {accuracy:.1%}   (always guessing '{baseline['class']}': "
        f"{baseline['test_accuracy']:.1%})\n\n"
    )
    config.REPORT_PATH.write_text(header + report)
    save_confusion_matrix_plot(cm, config.CONFUSION_MATRIX_PATH)

    print(header + report)
    print(f"Balanced accuracy (average recall): {recall.mean():.1%}   Macro F1: {f1.mean():.3f}")
    if confident_acc is not None:
        print(f"At confidence >= {config.CONFIDENCE_THRESHOLD:.0%}: "
              f"{confident_acc:.1%} accurate on {coverage:.1%} of images")
    print(f"\nSaved: {config.METRICS_PATH.name}, {config.REPORT_PATH.name}, "
          f"{config.CONFUSION_MATRIX_PATH.name} in {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()