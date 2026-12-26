"""Tests for the model and the shared inference helpers (no dataset needed)."""
import numpy as np
import pytest
import torch

from fer import config
from fer.inference import UNCERTAIN_LABEL, ProbabilitySmoother, decide_label
from fer.model import SmallCNN, load_model, save_model


def test_output_shape():
    net = SmallCNN().eval()
    out = net(torch.randn(2, 1, config.IMAGE_SIZE, config.IMAGE_SIZE))
    assert out.shape == (2, config.NUM_CLASSES)


def test_save_and_load_roundtrip(tmp_path):
    net = SmallCNN().eval()
    path = tmp_path / "model.pt"
    save_model(net, path)
    loaded = load_model(path)
    x = torch.randn(2, 1, config.IMAGE_SIZE, config.IMAGE_SIZE)
    with torch.no_grad():
        assert torch.allclose(net(x), loaded(x), atol=1e-6)


def test_missing_model_explains_how_to_train(tmp_path):
    with pytest.raises(FileNotFoundError, match="fer.train"):
        load_model(tmp_path / "none.pt")


def test_low_confidence_is_uncertain():
    flat = np.full(config.NUM_CLASSES, 1 / config.NUM_CLASSES)
    label, _ = decide_label(flat)
    assert label == UNCERTAIN_LABEL


def test_confident_prediction_gets_a_label():
    probs = np.full(config.NUM_CLASSES, 0.02)
    probs[config.CLASS_NAMES.index("happy")] = 0.88
    label, confidence = decide_label(probs)
    assert label == "happy"
    assert confidence == pytest.approx(0.88)


def test_smoother_averages_then_resets():
    smoother = ProbabilitySmoother(window=2)
    first, second = np.eye(config.NUM_CLASSES)[0], np.eye(config.NUM_CLASSES)[1]
    smoother.update(first)
    avg = smoother.update(second)
    assert avg[0] == pytest.approx(0.5) and avg[1] == pytest.approx(0.5)
    smoother.reset()
    assert smoother.update(second)[1] == pytest.approx(1.0)