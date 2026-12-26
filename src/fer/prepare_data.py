"""One-time helper: convert the image-folder version of FER-2013 into the CSV
format (emotion, pixels, Usage) that data.py expects.

Expected input layout (folder names are matched case-insensitively):
    <source>/train/<angry|disgust|fear|happy|sad|surprise|neutral>/Training_*.jpg
    <source>/test/<same seven folders>/PublicTest_*.jpg and PrivateTest_*.jpg

Split decision: the file names start with the dataset's original Usage tag
(Training / PublicTest / PrivateTest), so we reuse it. That reproduces the
official FER-2013 split exactly. If a file has no recognised prefix, we fall
back to its folder: train -> Training, test -> PrivateTest.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from fer import config

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
USAGE_PREFIXES = {
    "training": "Training",
    "publictest": "PublicTest",
    "privatetest": "PrivateTest",
}


def _read_gray(path: Path) -> np.ndarray | None:
    """Read an image as 48x48 grayscale, or return None if it can't be read."""
    # np.fromfile + imdecode (instead of cv2.imread) also works with
    # non-ASCII characters in Windows paths.
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    size = config.IMAGE_SIZE
    if img.shape != (size, size):
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def _find_dir(parent: Path, name: str) -> Path | None:
    """Find a subfolder by name, ignoring upper/lower case."""
    for child in parent.iterdir():
        if child.is_dir() and child.name.lower() == name.lower():
            return child
    return None


def _usage_from_name(path: Path, fallback: str) -> tuple[str, bool]:
    """Read the Usage tag from a file name like 'PublicTest_123.jpg'."""
    prefix = path.stem.split("_")[0].lower()
    if prefix in USAGE_PREFIXES:
        return USAGE_PREFIXES[prefix], True
    return fallback, False


def _collect(split_dir: Path, fallback_usage: str) -> list[tuple[int, np.ndarray, str]]:
    """Read every image under split_dir/<expression>/ -> (label, image, usage)."""
    rows = []
    unreadable = 0
    no_prefix = 0
    for label, name in enumerate(config.CLASS_NAMES):
        class_dir = _find_dir(split_dir, name)
        if class_dir is None:
            print(f"[prepare] Warning: no '{name}' folder inside {split_dir}")
            continue
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            img = _read_gray(path)
            if img is None:
                unreadable += 1
                continue
            usage, recognised = _usage_from_name(path, fallback_usage)
            no_prefix += 0 if recognised else 1
            rows.append((label, img, usage))
    if unreadable:
        print(f"[prepare] Warning: skipped {unreadable} unreadable image(s) in {split_dir}")
    if no_prefix:
        print(f"[prepare] Note: {no_prefix} file(s) had no Usage prefix; used '{fallback_usage}'.")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--source",
        type=Path,
        default=config.PROJECT_ROOT / "data" / "raw",
        help="Folder that contains the 'train' and 'test' folders.",
    )
    parser.add_argument("--output", type=Path, default=config.DATA_PATH)
    args = parser.parse_args()

    if not args.source.is_dir():
        raise SystemExit(
            f"Source folder not found: {args.source}\n"
            "Point --source at the folder that contains your 'train' and 'test' folders."
        )
    train_dir = _find_dir(args.source, "train")
    test_dir = _find_dir(args.source, "test")
    if train_dir is None or test_dir is None:
        raise SystemExit(
            f"Could not find both 'train' and 'test' folders inside {args.source}.\n"
            "If they are nested one level deeper, point --source at that inner folder."
        )

    print("[prepare] Reading train images...")
    rows = _collect(train_dir, fallback_usage="Training")
    print("[prepare] Reading test images...")
    rows += _collect(test_dir, fallback_usage="PrivateTest")
    if not rows:
        raise SystemExit("No images were found. Check the folder layout described at the top of this file.")

    df = pd.DataFrame(
        {
            "emotion": [label for label, _, _ in rows],
            "pixels": [" ".join(map(str, img.ravel().tolist())) for _, img, _ in rows],
            "Usage": [usage for _, _, usage in rows],
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    print(f"[prepare] Wrote {len(df)} rows to {args.output}")
    print(df["Usage"].value_counts().to_string())


if __name__ == "__main__   ":
    main()