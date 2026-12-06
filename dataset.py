"""Dataset loading shared by the CNN and KNN training scripts."""
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from config import DATASET_DIR, IMG_SIZE, LABELS

_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_dataset(root=DATASET_DIR, size=IMG_SIZE, limit_per_class=None):
    """Return (X, y): X uint8 BGR array (N, size, size, 3); y in {0 = no mask, 1 = mask}."""
    X, y = [], []
    for folder, label in LABELS.items():
        files = sorted(p for p in (root / folder).glob("*") if p.suffix.lower() in _EXT)
        if limit_per_class:
            files = files[:limit_per_class]
        if not files:
            raise FileNotFoundError(
                f"No images in {root / folder}. See README -> 'Dataset' for how to get one."
            )
        for p in files:
            img = cv2.imread(str(p))
            if img is None:
                continue
            X.append(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA))
            y.append(label)
    return np.stack(X), np.array(y, dtype=np.int64)


def split(X, y, seed=42):
    """Deterministic stratified 70 / 15 / 15 split -> train, val, test."""
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp, random_state=seed)
    return (Xtr, ytr), (Xva, yva), (Xte, yte)
