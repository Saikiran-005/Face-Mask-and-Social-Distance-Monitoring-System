"""OpenCV face detection. Each detected face == one person in the scene."""
import cv2
import numpy as np

from config import DNN_PROTO, DNN_WEIGHTS


class FaceDetector:
    """backend: 'auto' (DNN if weights exist, else Haar) | 'dnn' | 'haar'."""

    def __init__(self, backend="auto", conf=0.6):
        self.conf = conf
        have_dnn = DNN_PROTO.exists() and DNN_WEIGHTS.exists()
        if backend == "dnn" and not have_dnn:
            raise FileNotFoundError("DNN face model missing - run: python tools/download_models.py")
        self.backend = "dnn" if (backend in ("auto", "dnn") and have_dnn) else "haar"
        if self.backend == "dnn":
            self.net = cv2.dnn.readNetFromCaffe(str(DNN_PROTO), str(DNN_WEIGHTS))
        else:
            self.cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            if self.cascade.empty():
                raise RuntimeError("Could not load Haar cascade (need opencv-python 4.x).")

    def detect(self, bgr):
        """Return a list of (x, y, w, h) boxes in pixel coordinates."""
        return self._dnn(bgr) if self.backend == "dnn" else self._haar(bgr)

    def _haar(self, bgr):
        gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        faces = self.cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
        return [tuple(int(v) for v in f) for f in faces]

    def _dnn(self, bgr):
        h, w = bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(bgr, (300, 300)), 1.0, (300, 300), (104, 177, 123))
        self.net.setInput(blob)
        det = self.net.forward()[0, 0]
        boxes = []
        for _, _, score, x1, y1, x2, y2 in det:
            if score < self.conf:
                continue
            x1, x2 = int(np.clip(x1, 0, 1) * w), int(np.clip(x2, 0, 1) * w)
            y1, y2 = int(np.clip(y1, 0, 1) * h), int(np.clip(y2, 0, 1) * h)
            if x2 - x1 >= 20 and y2 - y1 >= 20:
                boxes.append((x1, y1, x2 - x1, y2 - y1))
        return boxes
