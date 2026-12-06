"""End-to-end analysis: frame -> faces -> mask probability -> distances -> compliance."""
from dataclasses import dataclass, field

import cv2
import numpy as np

import config
from sentinel import compliance, distance
from sentinel.detectors import FaceDetector


@dataclass(frozen=True)
class AnalysisConfig:
    model: str = "knn"                 # 'knn' | 'cnn' | 'ensemble'
    detector: str = "auto"             # 'auto' | 'dnn' | 'haar'
    det_conf: float = 0.6
    hfov_deg: float = config.DEFAULT_HFOV_DEG
    face_width_m: float = config.KNOWN_FACE_WIDTH_M
    safe_m: float = config.SAFE_DISTANCE_M
    critical_m: float = config.CRITICAL_DISTANCE_M
    strict: bool = False


@dataclass
class Result:
    personCount: int
    maskCompliantCount: int
    avgDistanceMeters: float | None
    minDistanceMeters: float | None
    complianceStatus: str
    analysisSummary: str
    faces: list = field(default_factory=list)      # dicts: box, mask_prob, has_mask, depth_m
    annotated: np.ndarray | None = None


class SentinelPipeline:
    def __init__(self, cfg: AnalysisConfig = AnalysisConfig()):
        self.cfg = cfg
        self.detector = FaceDetector(cfg.detector, cfg.det_conf)
        self.classifiers = []
        if cfg.model in ("knn", "ensemble"):
            from sentinel.mask_knn import KNNMaskClassifier
            self.classifiers.append(KNNMaskClassifier())
        if cfg.model in ("cnn", "ensemble"):
            from sentinel.mask_cnn import CNNMaskClassifier      # imports torch lazily
            self.classifiers.append(CNNMaskClassifier())
        if not self.classifiers:
            raise ValueError(f"Unknown model '{cfg.model}'")

    @staticmethod
    def _crop(img, box, pad=0.10):
        x, y, w, h = box
        px, py = int(w * pad), int(h * pad)
        x0, y0 = max(x - px, 0), max(y - py, 0)
        x1, y1 = min(x + w + px, img.shape[1]), min(y + h + py, img.shape[0])
        return img[y0:y1, x0:x1]

    def analyze(self, bgr, annotate=True) -> Result:
        cfg = self.cfg
        H, W = bgr.shape[:2]
        boxes = self.detector.detect(bgr)
        crops = [self._crop(bgr, b) for b in boxes]
        probs = (np.mean([c.predict_mask_prob(crops) for c in self.classifiers], axis=0)
                 if crops else np.zeros(0))
        has_mask = probs >= 0.5

        f_px = distance.focal_length_px(W, cfg.hfov_deg)
        pts = distance.faces_to_ground(boxes, W, f_px, cfg.face_width_m)
        avg_d, min_d = distance.summarize(pts)

        n, m = len(boxes), int(has_mask.sum())
        status = compliance.assess(n, m, min_d, cfg.safe_m, cfg.critical_m, strict=cfg.strict)

        if n == 0:
            summary = "No faces detected in frame."
        else:
            summary = f"{n} person(s): {m} masked, {n - m} unmasked."
            summary += (f" Closest pair {min_d:.2f} m (limit {cfg.safe_m:.1f} m)."
                        if min_d is not None else " Single person - no distancing check.")

        faces = [dict(box=b, mask_prob=float(p), has_mask=bool(p >= 0.5),
                      depth_m=float(pts[i, 1])) for i, (b, p) in enumerate(zip(boxes, probs))]
        res = Result(n, m, avg_d, min_d, status, summary, faces)
        if annotate:
            res.annotated = self._draw(bgr, res, pts)
        return res

    def _draw(self, bgr, res, pts):
        out = bgr.copy()
        cfg = self.cfg
        centres = [(x + w // 2, y + h // 2) for x, y, w, h in (f["box"] for f in res.faces)]
        # distance violations first so boxes are drawn on top
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                d = float(np.linalg.norm(pts[i] - pts[j]))
                if d < cfg.safe_m:
                    colour = (0, 0, 255) if d < cfg.critical_m else (0, 165, 255)
                    cv2.line(out, centres[i], centres[j], colour, 2)
                    mid = ((centres[i][0] + centres[j][0]) // 2, (centres[i][1] + centres[j][1]) // 2)
                    cv2.putText(out, f"{d:.1f}m", mid, cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
        for f in res.faces:
            x, y, w, h = f["box"]
            colour = (0, 200, 0) if f["has_mask"] else (0, 0, 255)
            p = f["mask_prob"] if f["has_mask"] else 1 - f["mask_prob"]
            label = f"{'Mask' if f['has_mask'] else 'No mask'} {p:.0%}"
            cv2.rectangle(out, (x, y), (x + w, y + h), colour, 2)
            cv2.putText(out, label, (x, max(y - 8, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
            cv2.putText(out, f"~{f['depth_m']:.1f}m from cam", (x, y + h + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)
        banner = {"Compliant": (0, 160, 0), "Non-Compliant": (0, 140, 255), "Critical": (0, 0, 220)}
        cv2.rectangle(out, (0, 0), (out.shape[1], 28), banner[res.complianceStatus], -1)
        cv2.putText(out, res.complianceStatus.upper(), (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        return out
