"""Photo mode: predict the facial expression in one image file.

Run:  python -m fer.predict --image path\\to\\photo.jpg

The image is read from disk and processed locally. Nothing is uploaded, and
no file is written unless you pass --save-annotated.

Remember: this predicts a *facial expression* from how a face looks in one
photo. It cannot tell how the person actually feels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from fer import config
from fer.inference import (
    DISCLAIMER,
    UNCERTAIN_LABEL,
    classify_face,
    crop_face,
    decide_label,
    detect_faces,
    load_face_detector,
)
from fer.model import load_model


def read_image(path: Path) -> np.ndarray | None:
    """Read a colour image. np.fromfile + imdecode also handles non-ASCII Windows paths."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def save_annotated(image: np.ndarray, box, text: str, out_path: Path) -> None:
    x, y, w, h = box
    annotated = image.copy()
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 0), 2)
    scale = max(0.5, w / 250)
    cv2.putText(annotated, text, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 200, 0), 2, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(out_path.suffix or ".png", annotated)
    if ok:
        encoded.tofile(str(out_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict the facial expression in a photo.")
    parser.add_argument("--image", type=Path, required=True, help="Path to a photo file.")
    parser.add_argument("--threshold", type=float, default=config.CONFIDENCE_THRESHOLD,
                        help="Below this confidence the answer is 'uncertain'.")
    parser.add_argument("--whole-image", action="store_true",
                        help="Treat the whole image as an already-cropped face "
                             "(use for tiny face crops such as FER-2013 images).")
    parser.add_argument("--save-annotated", type=Path, default=None,
                        help="Optional: save a copy with the face box and label drawn on it.")
    args = parser.parse_args()

    if not args.image.is_file():
        raise SystemExit(f"Image not found: {args.image}")
    image = read_image(args.image)
    if image is None:
        raise SystemExit(f"Could not read {args.image} as an image (is it a photo file?).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = load_model(device=device)
    except FileNotFoundError as err:
        raise SystemExit(str(err))

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if args.whole_image:
        h, w = gray.shape
        boxes = [(0, 0, w, h)]
    else:
        boxes = detect_faces(gray, load_face_detector())
    if not boxes:
        raise SystemExit(
            "No face found. The detector works best on clear, front-facing faces that\n"
            "fill a good part of the photo. Try a sharper, better-lit, front-on photo,\n"
            "or add --whole-image if the file is already a tight face crop."
        )
    if len(boxes) > 1:
        print(f"Found {len(boxes)} faces; using the largest one only.")
    box = boxes[0]

    probs = classify_face(model, crop_face(gray, box), device)
    label, confidence = decide_label(probs, args.threshold)

    print()
    if label == UNCERTAIN_LABEL:
        best = config.CLASS_NAMES[int(np.argmax(probs))]
        print(f"Predicted facial expression: {UNCERTAIN_LABEL} "
              f"(best guess '{best}' at {confidence:.0%}, below the {args.threshold:.0%} cut-off)")
    else:
        print(f"Predicted facial expression: {label} (confidence {confidence:.0%})")
    print("\nAll scores:")
    for i in np.argsort(probs)[::-1]:
        print(f"  {config.CLASS_NAMES[i]:9s} {probs[i]:6.1%}  {'#' * int(probs[i] * 30)}")
    print(f"\n{DISCLAIMER}")

    if args.save_annotated:
        save_annotated(image, box, f"{label} {confidence:.0%}", args.save_annotated)
        print(f"Saved annotated copy to {args.save_annotated}")


if __name__ == "__main__":
    main()