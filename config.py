"""Central configuration for SentinelAI (OpenCV + CNN + KNN edition)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"          # dataset/with_mask/*.jpg , dataset/without_mask/*.jpg
MODELS_DIR = ROOT / "models"
LOG_DIR = ROOT / "logs"
LOG_FILE = LOG_DIR / "events.csv"
FRAMES_DIR = LOG_DIR / "frames"

# --- mask classifier -------------------------------------------------------
IMG_SIZE = 64                            # face crops are resized to 64x64
LABELS = {"without_mask": 0, "with_mask": 1}   # folder name -> class id
CNN_PATH = MODELS_DIR / "mask_cnn.pt"
KNN_PATH = MODELS_DIR / "mask_knn.joblib"

# --- face detector (OpenCV DNN SSD, falls back to Haar cascade) -------------
DNN_PROTO = MODELS_DIR / "deploy.prototxt"
DNN_WEIGHTS = MODELS_DIR / "res10_300x300_ssd_iter_140000.caffemodel"

# --- distance estimation ----------------------------------------------------
KNOWN_FACE_WIDTH_M = 0.15                # average adult face width (metres)
DEFAULT_HFOV_DEG = 66.0                  # typical webcam / phone horizontal field of view
SAFE_DISTANCE_M = 2.0                    # same thresholds as the original Gemini prompt
CRITICAL_DISTANCE_M = 1.0
CRITICAL_MIN_PEOPLE = 3                  # "high density" for the Critical rule
