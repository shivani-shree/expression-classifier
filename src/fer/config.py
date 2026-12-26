"""Central configuration: paths, labels and hyperparameters."""
from pathlib import Path

# config.py lives at <root>/src/fer/config.py, so the project root is 2 levels up.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "fer2013.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_PATH = OUTPUT_DIR / "model.pt"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
REPORT_PATH = OUTPUT_DIR / "classification_report.txt"
CONFUSION_MATRIX_PATH = OUTPUT_DIR / "confusion_matrix.png"

# Order matches the integer codes in the FER-2013 `emotion` column.
# These are expression categories assigned by labelers to a face image;
# they are not ground truth about what anyone actually felt.
CLASS_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
NUM_CLASSES = len(CLASS_NAMES)

IMAGE_SIZE = 48  # FER-2013 images are 48x48 grayscale
TRAIN_USAGE = "Training"
VAL_USAGE = "PublicTest"
TEST_USAGE = "PrivateTest"

SEED = 42
BATCH_SIZE = 64
EPOCHS = 40
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOP_PATIENCE = 8  # stop if val accuracy hasn't improved for N epochs

# Below this (smoothed) confidence the demos show "uncertain" instead of a label.
CONFIDENCE_THRESHOLD = 0.50
SMOOTHING_WINDOW = 10  # number of recent frames averaged in the webcam demo