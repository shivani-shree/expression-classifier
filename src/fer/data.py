"""Data loading for FER-2013 (CSV with columns: emotion, pixels, Usage).

Pipeline: CSV -> validated numpy arrays -> train/val/test splits -> PyTorch loaders.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from fer import config

REQUIRED_COLUMNS = {"emotion", "pixels", "Usage"}

# Pixels are scaled to [0, 1], then shifted to roughly [-1, 1].
# The photo/webcam code must use the SAME preprocessing, so it imports `preprocess`.
MEAN, STD = 0.5, 0.5

DATASET_HELP = """\
Could not find the FER-2013 CSV at:
    {path}

How to get it:
  1. Create a free Kaggle account and search for the FER-2013 dataset
     (the "Challenges in Representation Learning: Facial Expression
     Recognition Challenge", or a dataset page offering fer2013.csv).
     You may need to accept the rules before downloading.
  2. Download and unzip it. You need a CSV with columns: emotion, pixels, Usage.
     (The competition file may be named icml_face_data.csv; that works too.)
  3. Rename/move it to:  {path}

Please check the dataset's own license and terms of use before using it.
"""


def load_fer_csv(path: str | Path = config.DATA_PATH) -> pd.DataFrame:
    """Read the CSV and check it has the columns we need."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(DATASET_HELP.format(path=path))

    df = pd.read_csv(path)
    # Some copies have stray spaces in headers (e.g. " pixels"), so strip them.
    df.columns = df.columns.str.strip()

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"{path} is missing column(s): {sorted(missing)}. "
            f"Found: {list(df.columns)}. Expected: emotion, pixels, Usage."
        )
    return df


def parse_dataframe(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn rows into (images, labels, usage). Bad rows are skipped, not fatal.

    images: (N, 48, 48) uint8, labels: (N,) int64, usage: (N,) str
    """
    n_pixels = config.IMAGE_SIZE * config.IMAGE_SIZE
    labels_raw = pd.to_numeric(df["emotion"], errors="coerce")
    usage_all = df["Usage"].astype(str).str.strip().to_numpy()

    images, labels, usage = [], [], []
    skipped = 0
    for pix, lab, use in zip(df["pixels"].astype(str), labels_raw, usage_all):
        # Skip rows with a missing or invalid label.
        if pd.isna(lab) or not (0 <= int(lab) < config.NUM_CLASSES):
            skipped += 1
            continue
        try:
            # int32 first so out-of-range values are caught, not silently wrapped.
            arr = np.array(pix.split(), dtype=np.int32)
        except (ValueError, OverflowError):
            skipped += 1
            continue
        if arr.size != n_pixels or arr.min() < 0 or arr.max() > 255:
            skipped += 1
            continue
        images.append(arr.astype(np.uint8).reshape(config.IMAGE_SIZE, config.IMAGE_SIZE))
        labels.append(int(lab))
        usage.append(use)

    if skipped:
        print(f"[data] Warning: skipped {skipped} malformed row(s).")
    if not images:
        raise ValueError("No valid rows found in the CSV.")

    return np.stack(images), np.array(labels, dtype=np.int64), np.array(usage)


def load_splits(path: str | Path = config.DATA_PATH) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {'train','val','test'} -> (images, labels) using the Usage column."""
    images, labels, usage = parse_dataframe(load_fer_csv(path))
    splits = {}
    for name, usage_value in (
        ("train", config.TRAIN_USAGE),
        ("val", config.VAL_USAGE),
        ("test", config.TEST_USAGE),
    ):
        mask = usage == usage_value
        if not mask.any():
            raise ValueError(
                f"No rows with Usage == '{usage_value}'. Found: {sorted(set(usage))}"
            )
        splits[name] = (images[mask], labels[mask])
    return splits


def class_counts(labels: np.ndarray) -> np.ndarray:
    """How many examples each class has (FER-2013 is very imbalanced)."""
    return np.bincount(labels, minlength=config.NUM_CLASSES)


def preprocess(img: np.ndarray) -> torch.Tensor:
    """48x48 uint8 grayscale -> normalized float tensor of shape (1, 48, 48)."""
    x = torch.from_numpy(img.astype(np.float32) / 255.0)
    x = (x - MEAN) / STD
    return x.unsqueeze(0)


def _augment(img: np.ndarray) -> np.ndarray:
    """Light augmentation: random horizontal flip + random shift up to 4 px.

    Kept mild on purpose: faces are tiny, and strong distortions can erase
    the subtle cues that separate one expression from another.
    """
    if np.random.rand() < 0.5:
        img = img[:, ::-1]
    pad = 4
    padded = np.pad(img, pad, mode="edge")
    dy, dx = np.random.randint(0, 2 * pad + 1, size=2)
    return padded[dy : dy + config.IMAGE_SIZE, dx : dx + config.IMAGE_SIZE]


class FERDataset(Dataset):
    """Wraps images + labels so PyTorch can fetch them one at a time."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.images = images
        self.labels = labels
        self.augment = augment  # only True for the training split

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.images[idx]
        if self.augment:
            img = _augment(img)
        return preprocess(np.ascontiguousarray(img)), int(self.labels[idx])


def make_loaders(
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = 0,  # 0 is the safest default on Windows
) -> dict[str, DataLoader]:
    """DataLoaders hand the model small shuffled batches instead of everything at once."""
    pin = torch.cuda.is_available()
    loaders = {}
    for name, (images, labels) in splits.items():
        train = name == "train"
        loaders[name] = DataLoader(
            FERDataset(images, labels, augment=train),
            batch_size=batch_size,
            shuffle=train,  # shuffle only for training
            num_workers=num_workers,
            pin_memory=pin,
        )
    return loaders


if __name__ == "__main__":
    # Quick sanity check: python -m fer.data
    try:
        splits = load_splits()
    except (FileNotFoundError, ValueError) as err:
        raise SystemExit(str(err))
    for name, (imgs, labs) in splits.items():
        counts = dict(zip(config.CLASS_NAMES, class_counts(labs).tolist()))
        print(f"{name:5s}: {len(labs):6d} images  {counts}")