"""KNN mask classifier on hand-crafted OpenCV features (HOG shape + HSV colour of the lower face)."""
import cv2
import joblib
import numpy as np

from config import IMG_SIZE, KNN_PATH

_HOG = cv2.HOGDescriptor((IMG_SIZE, IMG_SIZE), (16, 16), (8, 8), (8, 8), 9)


def extract_features(bgr):
    """One face crop (BGR, any size) -> 1-D float32 feature vector."""
    img = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    hog = _HOG.compute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)).ravel()
    lower = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[IMG_SIZE // 2:]          # mouth / nose / chin area
    hist = cv2.calcHist([lower], [0, 1], None, [8, 4], [0, 180, 0, 256]).ravel()
    hist /= hist.sum() + 1e-6
    return np.concatenate([hog, hist]).astype(np.float32)


def features_batch(crops):
    return np.stack([extract_features(c) for c in crops])


class KNNMaskClassifier:
    def __init__(self, path=KNN_PATH):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run: python train_knn.py")
        self.pipe = joblib.load(path)
        self._pos = list(self.pipe.classes_).index(1)                    # column of class 'with_mask'

    def predict_mask_prob(self, crops):
        """P(with_mask) for each BGR crop -> np.ndarray (N,)."""
        if len(crops) == 0:
            return np.zeros(0)
        return self.pipe.predict_proba(features_batch(crops))[:, self._pos]
