"""Tests for data loading, using a tiny fake CSV (no real dataset needed)."""
import numpy as np
import pandas as pd
import pytest

from fer import config
from fer.data import load_fer_csv, load_splits, parse_dataframe, preprocess

N_PIXELS = config.IMAGE_SIZE ** 2


def _row(label, usage, value=100):
    """One valid CSV row: every pixel has the same value."""
    return {"emotion": label, "pixels": " ".join([str(value)] * N_PIXELS), "Usage": usage}


def _write_csv(tmp_path, rows):
    path = tmp_path / "fake.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_missing_file_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="How to get it"):
        load_fer_csv(tmp_path / "does_not_exist.csv")


def test_missing_columns_are_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"emotion": [0], "pixels": ["1 2 3"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing column"):
        load_fer_csv(path)


def test_malformed_rows_are_skipped():
    df = pd.DataFrame([
        _row(3, "Training"),                                           # good
        _row(9, "Training"),                                           # label out of range
        {"emotion": 1, "pixels": "1 2 3", "Usage": "Training"},        # wrong pixel count
        _row(2, "Training", value=300),                                # pixel value > 255
    ])
    images, labels, _ = parse_dataframe(df)
    assert images.shape == (1, config.IMAGE_SIZE, config.IMAGE_SIZE)
    assert labels.tolist() == [3]


def test_splits_follow_usage_column(tmp_path):
    rows = [_row(0, "Training"), _row(1, "Training"),
            _row(2, "PublicTest"), _row(3, "PrivateTest")]
    splits = load_splits(_write_csv(tmp_path, rows))
    assert len(splits["train"][1]) == 2
    assert splits["val"][1].tolist() == [2]
    assert splits["test"][1].tolist() == [3]


def test_preprocess_scales_to_minus_one_and_one():
    white = preprocess(np.full((config.IMAGE_SIZE, config.IMAGE_SIZE), 255, dtype=np.uint8))
    black = preprocess(np.zeros((config.IMAGE_SIZE, config.IMAGE_SIZE), dtype=np.uint8))
    assert white.shape == (1, config.IMAGE_SIZE, config.IMAGE_SIZE)
    assert float(white.max()) == pytest.approx(1.0)
    assert float(black.min()) == pytest.approx(-1.0)