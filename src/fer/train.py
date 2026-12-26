"""Train the CNN from scratch on FER-2013.

Run:  python -m fer.train
Quick test:  python -m fer.train --epochs 2
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from fer import config
from fer.data import class_counts, load_splits, make_loaders
from fer.model import SmallCNN, count_parameters, save_model

TRAINING_LOG_PATH = config.OUTPUT_DIR / "training_log.json"


def set_seed(seed: int) -> None:
    """Make runs repeatable (same seed -> same starting weights and shuffling)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def majority_baseline(splits: dict) -> dict:
    """Accuracy of a 'model' that always predicts the most common training class.

    Any real model has to beat this, otherwise it has learned nothing useful.
    """
    train_labels = splits["train"][1]
    majority = int(np.argmax(class_counts(train_labels)))
    result = {"class": config.CLASS_NAMES[majority]}
    for name, (_, labels) in splits.items():
        result[f"{name}_accuracy"] = float((labels == majority).mean())
    return result


def make_class_weights(train_labels: np.ndarray, device: torch.device) -> torch.Tensor:
    """Gentle re-weighting: rarer classes get a bigger weight (1/sqrt(count)).

    Full inverse-frequency weights can over-correct and make training unstable
    with a class as small as 'disgust', so we use the square root.
    """
    counts = np.maximum(class_counts(train_labels), 1).astype(np.float64)
    weights = 1.0 / np.sqrt(counts)
    weights /= weights.mean()  # keep the average weight at 1
    return torch.tensor(weights, dtype=torch.float32, device=device)


def run_epoch(model, loader, criterion, device, optimizer=None, desc=""):
    """One pass over a loader. Trains if an optimizer is given, else just evaluates."""
    training = optimizer is not None
    model.train(training)  # dropout/BatchNorm behave differently in train vs eval
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()   # work out how each weight contributed to the error
                optimizer.step()  # nudge the weights to reduce it
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += labels.size(0)
    return total_loss / seen, correct / seen


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the FER-2013 expression CNN.")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--no-class-weights", action="store_true",
                        help="Treat all classes equally in the loss.")
    args = parser.parse_args()

    set_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Device: {device}")

    # --- Data -----------------------------------------------------------------
    try:
        splits = load_splits()
    except (FileNotFoundError, ValueError) as err:
        raise SystemExit(str(err))  # prints the friendly "how to get the dataset" text
    for name, (_, labels) in splits.items():
        print(f"[train] {name:5s}: {len(labels)} images")

    baseline = majority_baseline(splits)
    print(
        f"[train] Majority-class baseline (always '{baseline['class']}'): "
        f"val {baseline['val_accuracy']:.1%}, test {baseline['test_accuracy']:.1%}"
    )

    loaders = make_loaders(splits, batch_size=args.batch_size)

    # --- Model, loss, optimizer -------------------------------------------------
    model = SmallCNN().to(device)  # random initialization, no pretrained weights
    print(f"[train] Model has {count_parameters(model):,} trainable parameters")

    weights = None if args.no_class_weights else make_class_weights(splits["train"][1], device)
    train_criterion = nn.CrossEntropyLoss(weight=weights)
    val_criterion = nn.CrossEntropyLoss()  # plain loss so val numbers are comparable
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=config.WEIGHT_DECAY
    )
    # Halve the learning rate if validation accuracy stops improving for 3 epochs.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    # --- Training loop ------------------------------------------------------------
    history = []
    best_val_acc, best_epoch, epochs_without_gain = 0.0, 0, 0
    started = time.time()
    try:
        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = run_epoch(
                model, loaders["train"], train_criterion, device, optimizer, desc="train"
            )
            val_loss, val_acc = run_epoch(
                model, loaders["val"], val_criterion, device, desc="val"
            )
            scheduler.step(val_acc)
            lr_now = optimizer.param_groups[0]["lr"]
            history.append({
                "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                "val_loss": val_loss, "val_acc": val_acc, "lr": lr_now,
            })
            print(
                f"[train] epoch {epoch:2d}/{args.epochs}  "
                f"train loss {train_loss:.3f} acc {train_acc:.1%}  |  "
                f"val loss {val_loss:.3f} acc {val_acc:.1%}  |  lr {lr_now:.2g}"
            )

            if val_acc > best_val_acc:
                best_val_acc, best_epoch, epochs_without_gain = val_acc, epoch, 0
                save_model(model)  # keep only the best version seen so far
            else:
                epochs_without_gain += 1
                if epochs_without_gain >= config.EARLY_STOP_PATIENCE:
                    print(f"[train] Early stopping: no improvement for "
                          f"{config.EARLY_STOP_PATIENCE} epochs.")
                    break
    except KeyboardInterrupt:
        print("\n[train] Stopped by user (Ctrl+C). Keeping the best model saved so far.")

    if best_epoch == 0:
        raise SystemExit("[train] No epoch finished, so no model was saved.")

    # --- Save a log for evaluate.py and your own records ----------------------------
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log = {
        "baseline": baseline,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "class_weights_used": not args.no_class_weights,
        "seconds": round(time.time() - started, 1),
        "history": history,
    }
    TRAINING_LOG_PATH.write_text(json.dumps(log, indent=2))

    print(f"[train] Best validation accuracy {best_val_acc:.1%} at epoch {best_epoch} "
          f"(baseline {baseline['val_accuracy']:.1%}).")
    print(f"[train] Model saved to {config.MODEL_PATH}")
    print("[train] Next: python -m fer.evaluate   (final test-set results)")


if __name__ == "__main__":
    main()