"""Generate a tiny SYNTHETIC cartoon-face dataset so you can smoke-test the training pipeline.
The resulting models are NOT usable on real footage - download a real dataset (see README)."""
import cv2
import numpy as np

from config import DATASET_DIR, IMG_SIZE

rng = np.random.default_rng(0)
S = IMG_SIZE
for cls in ("with_mask", "without_mask"):
    (DATASET_DIR / cls).mkdir(parents=True, exist_ok=True)
    for i in range(300):
        img = np.full((S, S, 3), rng.integers(40, 220, 3), np.uint8)
        skin = tuple(int(v) for v in rng.integers([90, 120, 180], [150, 170, 240]))
        cv2.ellipse(img, (S // 2, S // 2), (24, 29), 0, 0, 360, skin, -1)
        for ex in (S // 2 - 9, S // 2 + 9):
            cv2.circle(img, (ex, S // 2 - 8), 2, (30, 30, 30), -1)
        if cls == "with_mask":
            col = tuple(int(v) for v in rng.choice([[230, 200, 120], [250, 250, 250], [120, 120, 120]]))
            cv2.rectangle(img, (S // 2 - 22, S // 2 + 1), (S // 2 + 22, S // 2 + 26), col, -1)
        else:
            cv2.ellipse(img, (S // 2, S // 2 + 14), (8, 3), 0, 0, 180, (60, 60, 200), 2)
        noise = rng.normal(0, 8, img.shape)
        cv2.imwrite(str(DATASET_DIR / cls / f"{i:04d}.png"), np.clip(img + noise, 0, 255).astype(np.uint8))
print("wrote synthetic dataset to", DATASET_DIR)
