"""Plot the training history as outputs/training_curves.png.

Run:  python -m fer.plot_training
Reads outputs/training_log.json, which `python -m fer.train` writes.
"""
import json

import matplotlib

matplotlib.use("Agg")  # draw straight to a file; no window needed
import matplotlib.pyplot as plt

from fer import config

LOG_PATH = config.OUTPUT_DIR / "training_log.json"
OUT_PATH = config.OUTPUT_DIR / "training_curves.png"


def main() -> None:
    if not LOG_PATH.exists():
        raise SystemExit(f"No training log at {LOG_PATH}.\nTrain first:  python -m fer.train")
    log = json.loads(LOG_PATH.read_text())
    history = log["history"]
    epochs = [row["epoch"] for row in history]

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))

    # Note: training loss uses class weights and validation loss does not, so
    # the two loss curves are not directly comparable. Their trends still are.
    ax_loss.plot(epochs, [r["train_loss"] for r in history], label="training")
    ax_loss.plot(epochs, [r["val_loss"] for r in history], label="validation")
    ax_loss.set_title("Loss (lower is better)")
    ax_loss.set_xlabel("Epoch")

    ax_acc.plot(epochs, [r["train_acc"] for r in history], label="training")
    ax_acc.plot(epochs, [r["val_acc"] for r in history], label="validation")
    ax_acc.axhline(log["baseline"]["val_accuracy"], color="gray", linestyle="--",
                   label=f"always '{log['baseline']['class']}'")
    ax_acc.axvline(log["best_epoch"], color="green", linestyle=":",
                   label=f"best epoch ({log['best_epoch']})")
    ax_acc.set_title("Accuracy (higher is better)")
    ax_acc.set_xlabel("Epoch")

    for ax in (ax_loss, ax_acc):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=150)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()