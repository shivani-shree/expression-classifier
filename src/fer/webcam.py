"""Webcam demo (opt-in): live facial-expression predictions.

Run:  python -m fer.webcam --enable-camera

Privacy: the camera stays OFF unless you pass --enable-camera. Frames are
processed in memory and then discarded. This file never saves video or
images and never sends anything over the network.

Remember: this predicts a *facial expression* from how a face looks. It
cannot tell how the person actually feels, and it is wrong often.
"""
from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np
import torch

from fer import config
from fer.inference import (
    UNCERTAIN_LABEL,
    ProbabilitySmoother,
    classify_face,
    crop_face,
    decide_label,
    detect_faces,
    load_face_detector,
)
from fer.model import load_model

WINDOW_NAME = "Facial expression demo (press q to quit)"
MAX_MISSED_FRAMES = 5  # frames without a face before the smoothing memory is cleared

OPT_IN_MESSAGE = """\
The webcam demo is opt-in: the camera stays off unless you ask for it.

To start it:   python -m fer.webcam --enable-camera

What it does:
  - opens your camera and shows a live window with a box and label on your face
  - predicts a FACIAL EXPRESSION only; it cannot tell how you really feel
  - processes each frame in memory only: no video or images are saved or sent anywhere
  - press q (or Esc) in the window to stop
"""

CAMERA_HELP = """\
Could not open the camera (index {index}).

Things to try:
  - Close other apps that may be using the camera (Teams, Zoom, browser tabs).
  - Windows: Settings > Privacy & security > Camera > allow camera access, and
    turn on "Let desktop apps access your camera".
  - Try another camera:  python -m fer.webcam --enable-camera --camera-index 1
  - If this computer has no camera, use photo mode instead:
        python -m fer.predict --image path\\to\\photo.jpg
"""


def open_camera(index: int):
    """Open the camera, or return None. CAP_DSHOW starts much faster on Windows."""
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    return cap


def draw_text(frame, text, origin, color, scale=0.7, thickness=2):
    """Text on a dark strip so it stays readable on any background."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = origin
    cv2.rectangle(frame, (x - 4, y - h - 6), (x + w + 4, y + base), (0, 0, 0), -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thickness, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live facial-expression demo (opt-in).")
    parser.add_argument("--enable-camera", action="store_true",
                        help="Required. Confirms you want the camera turned on.")
    parser.add_argument("--camera-index", type=int, default=0,
                        help="Which camera to use (0 = default).")
    parser.add_argument("--threshold", type=float, default=config.CONFIDENCE_THRESHOLD,
                        help="Below this confidence the label is 'uncertain'.")
    parser.add_argument("--window", type=int, default=config.SMOOTHING_WINDOW,
                        help="Number of recent frames to average.")
    args = parser.parse_args()

    # Opt-in gate: without the flag we explain and exit. The camera is never touched.
    if not args.enable_camera:
        print(OPT_IN_MESSAGE)
        raise SystemExit(0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = load_model(device=device)
    except FileNotFoundError as err:
        raise SystemExit(str(err))
    detector = load_face_detector()

    cap = open_camera(args.camera_index)
    if cap is None:
        raise SystemExit(CAMERA_HELP.format(index=args.camera_index))

    smoother = ProbabilitySmoother(args.window)
    missed = 0
    print("Camera on. Press q (or Esc) in the video window to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Lost the camera feed (was it unplugged or taken by another app?).")
                break
            frame = cv2.flip(frame, 1)  # mirror view feels natural
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            boxes = detect_faces(gray, detector)
            if boxes:
                missed = 0
                x, y, w, h = boxes[0]  # largest face only
                probs = classify_face(model, crop_face(gray, boxes[0]), device)
                label, conf = decide_label(smoother.update(probs), args.threshold)
                if label == UNCERTAIN_LABEL:
                    color, text = (0, 165, 255), UNCERTAIN_LABEL  # orange
                else:
                    color, text = (0, 200, 0), f"{label} {conf:.0%}"  # green
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                draw_text(frame, text, (x, max(25, y - 10)), color)
            else:
                missed += 1
                if missed >= MAX_MISSED_FRAMES:
                    smoother.reset()
                draw_text(frame, "no face detected", (10, 60), (200, 200, 200), scale=0.6, thickness=1)

            height = frame.shape[0]
            draw_text(frame, "Camera on - frames are not saved or sent anywhere",
                      (10, 25), (255, 255, 255), scale=0.5, thickness=1)
            draw_text(frame, "Predicts a facial expression only, not feelings | q = quit",
                      (10, height - 12), (255, 255, 255), scale=0.5, thickness=1)

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or Esc
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break  # window closed with the X button
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()  # turns the camera (and its light) off
        cv2.destroyAllWindows()
        print("Camera off.")


if __name__ == "__main__":
    main()