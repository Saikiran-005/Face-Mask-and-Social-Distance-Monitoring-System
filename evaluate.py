"""Compare KNN vs CNN vs ensemble on the held-out test split.   Usage: python evaluate.py"""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from config import CNN_PATH, KNN_PATH
from sentinel.dataset import load_dataset, split

X, y = load_dataset()
_, _, (Xte, yte) = split(X, y)          # same seed as the training scripts -> same test set
scores = {}
if KNN_PATH.exists():
    from sentinel.mask_knn import KNNMaskClassifier
    scores["KNN"] = KNNMaskClassifier().predict_mask_prob(list(Xte))
if CNN_PATH.exists():
    from sentinel.mask_cnn import CNNMaskClassifier
    scores["CNN"] = CNNMaskClassifier().predict_mask_prob(list(Xte))
if len(scores) == 2:
    scores["Ensemble"] = np.mean(list(scores.values()), axis=0)
if not scores:
    raise SystemExit("No trained models found. Run train_knn.py and/or train_cnn.py first.")

print(f"{'model':<10}{'acc':>8}{'prec':>8}{'recall':>8}{'f1':>8}   confusion [[TN FP] [FN TP]]")
for name, p in scores.items():
    pred = (p >= 0.5).astype(int)
    print(f"{name:<10}{accuracy_score(yte, pred):8.3f}{precision_score(yte, pred):8.3f}"
          f"{recall_score(yte, pred):8.3f}{f1_score(yte, pred):8.3f}   "
          f"{confusion_matrix(yte, pred).tolist()}")
