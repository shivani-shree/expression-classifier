"""Shared helpers for the photo and webcam modes.

Pipeline: find a face -> crop to 48x48 grayscale -> model -> probabilities
-> (optionally smooth over recent frames) -> label, or "uncertain".

Everything here describes a *facial expression* in an image. It cannot tell
how a person actually feels.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np
import torch

from fer import config
from fer.data import preprocess  # SAME preprocessing as training

UNCERTAIN_LABEL = "uncertain"
DISCLAIMER = "Predicts a facial expression only - not how anyone actually feels."


def load_face_detector() -> cv2.CascadeClassifier:
    """OpenCV's bundled Haar cascade (ships inside the opencv-python package)."""
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(path)
    if detector.empty():
        raise RuntimeError(
            f"Could not load OpenCV's face detector from {path}.\n"
            "Try reinstalling OpenCV:  pip install --force-reinstall opencv-python"
        )
    return detector


def detect_faces(gray: np.ndarray, detector: cv2.CascadeClassifier) -> list[tuple[int, int, int, int]]:
    """Return face boxes (x, y, w, h), largest first.

    This detector mainly finds front-facing faces. Side views, strong shadows,
    masks, or very small faces are often missed - that is a limit of the method.
    """
    boxes = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
    )
    boxes = [tuple(int(v) for v in b) for b in boxes]
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return boxes


def crop_face(gray: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Cut the face out and resize it to the 48x48 size the model was trained on."""
    x, y, w, h = box
    face = gray[y : y + h, x : x + w]
    return cv2.resize(face, (config.IMAGE_SIZE, config.IMAGE_SIZE), interpolation=cv2.INTER_AREA)


@torch.no_grad()
def classify_face(model, face: np.ndarray, device) -> np.ndarray:
    """48x48 uint8 grayscale face -> array of 7 probabilities (adding up to 1)."""
    x = preprocess(face).unsqueeze(0).to(device)  # shape (1, 1, 48, 48)
    return torch.softmax(model(x), dim=1)[0].cpu().numpy()


def decide_label(probs: np.ndarray, threshold: float = config.CONFIDENCE_THRESHOLD) -> tuple[str, float]:
    """Top expression and its confidence, or "uncertain" if confidence is low.

    "Confidence" is just the model's top percentage. It can be high and still
    be wrong, so treat it as a rough signal only.
    """
    top = int(np.argmax(probs))
    confidence = float(probs[top])
    if confidence < threshold:
        return UNCERTAIN_LABEL, confidence
    return config.CLASS_NAMES[top], confidence


class ProbabilitySmoother:
    """Average the probabilities of the last N frames so the label doesn't flicker.

    We average probabilities (not labels) so a brief low-confidence frame
    softens the result instead of flipping it.
    """

    def __init__(self, window: int = config.SMOOTHING_WINDOW):
        self._recent: deque[np.ndarray] = deque(maxlen=window)

    def update(self, probs: np.ndarray) -> np.ndarray:
        self._recent.append(probs)
        return np.mean(self._recent, axis=0)

    def reset(self) -> None:
        """Call when the face disappears, so old frames don't leak into the next face."""
        self._recent.clear()


if __name__ == "__main__":
    # Tiny sanity check: python -m fer.inference
    load_face_detector()
    print("Face detector loaded OK.")

    flat = np.full(config.NUM_CLASSES, 1 / config.NUM_CLASSES)
    print("Evenly split probabilities ->", decide_label(flat))  # expect 'uncertain'

    sure = np.zeros(config.NUM_CLASSES)
    sure[config.CLASS_NAMES.index("happy")] = 0.9
    sure[0] = 0.1
    print("90% happy ->", decide_label(sure))  # expect ('happy', 0.9)

    smoother = ProbabilitySmoother(window=3)
    for _ in range(3):
        avg = smoother.update(sure)
    print("Smoothed 90% happy ->", decide_label(avg))
    print(DISCLAIMER)