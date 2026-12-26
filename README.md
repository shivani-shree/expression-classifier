# Facial-Expression Classifier (FER-2013, small CNN from scratch)

A small convolutional neural network, trained from random initialization (no
pretrained models or weights), that classifies a face image into one of seven
**facial-expression** labels from the FER-2013 dataset: angry, disgust, fear,
happy, sad, surprise, neutral.

> **What this is, and is not.** The model predicts which *facial expression
> label* a face image most resembles. It does **not** know how anyone actually
> feels: a smile can be polite or sarcastic, and a neutral face can hide any
> feeling. Read its output as "this face looks like the dataset's *happy*
> examples", never as "this person is happy". See [Limitations](#limitations).

**Contents:** [How it works](#how-it-works) · [Project layout](#project-layout) ·
[1. Install](#1-install) · [2. Get the dataset](#2-get-the-dataset) ·
[3. Train](#3-train) · [4. Evaluate](#4-evaluate) ·
[5. Predict from a photo](#5-predict-from-a-photo) ·
[6. Webcam demo](#6-webcam-demo-opt-in) · [7. Tests](#7-tests) ·
[Results](#results) · [Limitations](#limitations) · [Privacy](#privacy) ·
[Dataset and license](#dataset-and-license)

## How it works

**The whole pipeline**

```mermaid
flowchart LR
    A["FER-2013 download<br/>image folders or CSV"] --> B["prepare_data.py<br/>folders to CSV"]
    B --> C[("data/fer2013.csv")]
    C --> D["data.py<br/>parse, split, augment"]
    D --> E["train.py<br/>baseline, then train the CNN"]
    E --> F[("outputs/model.pt")]
    F --> G["evaluate.py<br/>metrics and confusion matrix"]
    F --> H["predict.py<br/>photo mode"]
    F --> I["webcam.py<br/>opt-in live demo"]
    H -. uses .-> J["inference.py<br/>face detection, smoothing, uncertain"]
    I -. uses .-> J
```

**How the data is split.** Each split has a different job. The test split is
used only for the final grade, never for choosing settings.

```mermaid
flowchart LR
    D["FER-2013<br/>35,887 images"] --> T["Training: 28,709<br/>the model learns from these"]
    D --> V["PublicTest: 3,589<br/>validation, picks the best epoch"]
    D --> X["PrivateTest: 3,589<br/>final exam for evaluate.py"]
```

**The network.** Three blocks of convolutions find patterns in the face (edges,
then mouth and brow shapes), shrinking the image each time. A small classifier
turns the result into 7 scores, and softmax turns those into percentages.

```mermaid
flowchart LR
    I["Input<br/>1 x 48 x 48 grayscale"] --> B1["Block 1<br/>2 conv, 32 channels<br/>pool to 24 x 24"]
    B1 --> B2["Block 2<br/>2 conv, 64 channels<br/>pool to 12 x 12"]
    B2 --> B3["Block 3<br/>2 conv, 128 channels<br/>pool to 6 x 6"]
    B3 --> F["Flatten<br/>4,608 values"]
    F --> H["Dense 256<br/>with dropout"]
    H --> O["7 scores<br/>softmax to percentages"]
```

## Project layout

```
expression-classifier/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── data/                 # you add the dataset here (not in git)
│   └── raw/              # image-folder version: train/ and test/
├── docs/images/          # pictures used in this README
├── src/fer/
│   ├── config.py         # paths, labels, hyperparameters
│   ├── prepare_data.py   # image folders -> data/fer2013.csv (one-time)
│   ├── data.py           # CSV loading, validation, datasets, augmentation
│   ├── model.py          # the CNN, save/load
│   ├── train.py          # training, majority-class baseline, saves best model
│   ├── evaluate.py       # test-set metrics, confusion matrix
│   ├── plot_training.py  # training curves chart
│   ├── inference.py      # shared: face detection, smoothing, "uncertain"
│   ├── predict.py        # photo mode
│   └── webcam.py         # webcam demo (opt-in)
├── tests/
└── outputs/              # generated: model.pt, metrics.json, confusion_matrix.png, ...
```

## 1. Install

Written for Python 3.10 or newer. It was developed and tested only with
Python 3.14.2 on Windows, so other versions and systems are untested.

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```
If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

**macOS / Linux**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Notes:
- OpenCV is pinned below version 5 because OpenCV 5 no longer ships the Haar
  face detector (`CascadeClassifier`) in the standard package.
- `pip install torch` gives the CPU build on Windows. To use an NVIDIA GPU,
  install the CUDA build using the command from the "Get Started" selector on
  pytorch.org. The code uses the GPU automatically when PyTorch can see one.

## 2. Get the dataset

The dataset is **not included** and is not stored in git. Download FER-2013
yourself (see [Dataset and license](#dataset-and-license) and read the terms
first). It comes in one of two forms. Use either one.

**A. Image folders** (a `train` folder and a `test` folder, each with one
subfolder per expression). This is the form used for the results below. Put
them here:

```
data/raw/train/angry/...   data/raw/test/angry/...
```

Then convert them to the CSV format used by this project (about a minute):

```powershell
python -m fer.prepare_data
```

If your folders live elsewhere: `python -m fer.prepare_data --source "D:\path\to\folder"`.
The file names (`Training_*`, `PublicTest_*`, `PrivateTest_*`) are used to rebuild
the dataset's official split. Expected output: 35,887 rows (28,709 Training,
3,589 PublicTest, 3,589 PrivateTest).

**B. CSV** with columns `emotion`, `pixels`, `Usage`. Save it as
`data/fer2013.csv`.

Check that it loads:

```powershell
python -m fer.data
```

If the file is missing, this prints instructions instead of crashing.

## 3. Train

```powershell
python -m fer.train
```

- Trains from random initialization for up to 40 epochs, with early stopping.
- Prints the **majority-class baseline** (always guessing the most common class).
- Uses gentle class weights so rare expressions count more
  (`--no-class-weights` to turn off).
- Keeps the best model by validation accuracy in `outputs/model.pt` and logs the
  run to `outputs/training_log.json`.
- Quick test: `python -m fer.train --epochs 2`.
- Reference timing: 40 epochs took about 98 minutes on a laptop CPU.

`Ctrl+C` stops training and keeps the best model so far. Training always starts
from a fresh random model, so a new run replaces the old one. Back up
`outputs/model.pt` first if you want to keep it.

```mermaid
flowchart TD
    S["Start: random weights"] --> L["Load train, validation and test splits"]
    L --> B["Print the majority-class baseline"]
    B --> E["One epoch: all training images, in batches of 64"]
    E --> G["Guess, measure the loss, adjust the weights"]
    G --> V["Check accuracy on validation images"]
    V --> Q{"Best validation accuracy so far?"}
    Q -- Yes --> SV["Save outputs/model.pt"]
    Q -- No --> W{"8 epochs in a row without improvement?"}
    SV --> M{"Epochs left?"}
    W -- Yes --> Z["Stop and keep the best model"]
    W -- No --> M
    M -- Yes --> E
    M -- No --> Z
```

To draw the training curves chart (`outputs/training_curves.png`):

```powershell
python -m fer.plot_training
```

![Training curves](docs/images/training_curves.png)

*Training and validation loss and accuracy per epoch. Training numbers are lower
partly because dropout and augmentation make training images harder, and training
loss uses class weights while validation loss does not.*

## 4. Evaluate

```powershell
python -m fer.evaluate
```

Runs the saved model once on the test split and writes
`outputs/metrics.json`, `outputs/classification_report.txt` and
`outputs/confusion_matrix.png`.

## 5. Predict from a photo

```powershell
python -m fer.predict --image "C:\path\to\photo.jpg"
```

Options: `--whole-image` (the file is already a tight face crop, as with
FER-2013 images), `--threshold 0.5`, `--save-annotated outputs\result.jpg`.
The image is processed locally and nothing is uploaded. If several faces are
found, only the largest is used.

## 6. Webcam demo (opt-in)

```powershell
python -m fer.webcam --enable-camera
```

- The camera stays **off** unless you pass `--enable-camera`.
- Frames are processed in memory and discarded. The code never saves video or
  images and has no network code.
- It detects the largest face, classifies the visible expression, and averages
  the model's probabilities over the last 10 frames (`--window N`) to avoid
  flicker.
- If the smoothed confidence is below 50% (`--threshold`), it shows
  **uncertain** instead of a label.
- Quit with `q` or `Esc` in the video window. If the camera does not open, the
  program prints troubleshooting steps. Photo mode works without a camera.

What happens for every video frame:

```mermaid
flowchart TD
    A["Camera frame, in memory only"] --> B["Convert to grayscale"]
    B --> C{"Face found?"}
    C -- No --> D["Show no face detected<br/>clear smoothing after 5 missed frames"]
    C -- Yes --> E["Crop the largest face, resize to 48 x 48"]
    E --> F["CNN gives 7 probabilities"]
    F --> G["Average over the last 10 frames"]
    G --> H{"Top probability at least 50 percent?"}
    H -- Yes --> I["Show expression and confidence"]
    H -- No --> J["Show uncertain"]
    I --> K["Draw on the frame, show it, discard it"]
    J --> K
    D --> K
```

## 7. Tests

```powershell
python -m pytest -q
```

The tests use tiny fake data, so they need neither the dataset nor a trained model.

## Results

Test split (PrivateTest, 3,589 images), from a single 40-epoch run on CPU
(seed 42, class weights on, best epoch 39, validation accuracy 63.7%):

| Metric | Value |
|---|---|
| Accuracy | **65.1%** |
| Majority-class baseline (always "happy") | 24.5% |
| Balanced accuracy (mean per-class recall) | 65.4% |
| Macro F1 | 0.624 |
| Accuracy when confidence >= 50% | 76.8%, covering 67.6% of images |

| Expression | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| angry | 0.551 | 0.576 | 0.563 | 491 |
| disgust | 0.489 | 0.782 | 0.601 | 55 |
| fear | 0.529 | 0.309 | 0.390 | 528 |
| happy | 0.895 | 0.848 | 0.871 | 879 |
| sad | 0.484 | 0.571 | 0.524 | 594 |
| surprise | 0.745 | 0.815 | 0.778 | 416 |
| neutral | 0.613 | 0.677 | 0.643 | 626 |

![Confusion matrix](docs/images/confusion_matrix.png)

*Confusion matrix on the test split. Each row is the dataset's label and each
column is the model's prediction, so the diagonal is correct answers. Everything
off the diagonal shows which expressions get mixed up.*

About the numbers:
- These scores measure agreement with the dataset's labels, not anyone's real feelings.
- The test split was evaluated several times (after a 15-epoch run, after a small
  code fix, and after the 40-epoch run). It was not used to tune any setting, but
  treat the result as approximate. A different random seed would shift it by
  about a point.
- `disgust` has only 55 test images (and 436 training images), so its numbers are very noisy.
- Your results will differ slightly from these.

## Limitations

- **Expression is not emotion.** The model sees pixels of a face. It cannot know
  the context, the person, or what they feel. Do not use it to judge, monitor or
  make decisions about people (for example hiring, grading, security or health).
- **It is wrong often.** About 1 in 3 predictions on the test set disagrees with
  the dataset's label, and `fear` is found less than a third of the time.
- **Noisy labels.** FER-2013 labels were assigned by crowd annotators and are
  inconsistent. Human agreement with them is limited, which caps what any model
  can learn.
- **Class imbalance.** `happy` has far more examples than `disgust`. Class
  weights help but do not remove this, and rare classes get over- or under-predicted.
- **Narrow training data.** The images are 48x48 grayscale, mostly centered
  close-ups. Webcam video and ordinary photos differ in lighting, angle,
  resolution and distance, so real-world accuracy is likely lower than the test score.
- **Posed versus spontaneous.** Exaggerated expressions are easier to classify than
  natural, subtle ones.
- **Face detection.** The built-in OpenCV detector mostly finds front-facing
  faces and misses side views, masks, heavy shadows and very small faces.
- **Possible bias.** The dataset has no demographic information, so we have not
  measured differences across age, gender or skin tone. Performance is likely to
  vary across groups.
- **Confidence is not correctness.** The percentages are not calibrated
  probabilities; the model can be confidently wrong. "Uncertain" only means the
  top score was below the cut-off.
- **One run, one seed.** No hyperparameter search was done.

## Privacy

Everything runs locally. Photo mode reads the file you name. The webcam is off
unless you opt in, and no video or images are saved or sent anywhere.

## Dataset and license

FER-2013 was introduced for the ICML 2013 "Challenges in Representation
Learning: Facial Expression Recognition Challenge". It is **not included** in
this repository and is not redistributed here.

I used the image-folder copy on Kaggle:
[msambare/fer2013](https://www.kaggle.com/datasets/msambare/fer2013).

Follow the license and terms of use shown on that page. Several copies of
FER-2013 exist online, and their terms can differ, so check the page you
actually downloaded from.