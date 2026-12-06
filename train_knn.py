"""Train the KNN mask classifier.   Usage: python train_knn.py [--limit 2000]"""
import argparse

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import KNN_PATH, MODELS_DIR
from sentinel.dataset import load_dataset, split
from sentinel.mask_knn import features_batch

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None, help="max images per class (for quick runs)")
args = ap.parse_args()

X, y = load_dataset(limit_per_class=args.limit)
(Xtr, ytr), (Xva, yva), (Xte, yte) = split(X, y)
print(f"train={len(Xtr)} val={len(Xva)} test={len(Xte)}")

Ftr, Fva, Fte = (features_batch(a) for a in (Xtr, Xva, Xte))
pipe = Pipeline([("scale", StandardScaler()), ("pca", PCA()),
                 ("knn", KNeighborsClassifier(weights="distance"))])
grid = {"pca__n_components": [30, 60], "knn__n_neighbors": [3, 5, 7, 11]}
search = GridSearchCV(pipe, grid, cv=5, scoring="f1", n_jobs=-1)
search.fit(np.vstack([Ftr, Fva]), np.concatenate([ytr, yva]))      # CV replaces a separate val set
print("best params:", search.best_params_, f"cv-f1={search.best_score_:.3f}")

print("\nTest-set report (never seen during tuning):")
print(classification_report(yte, search.predict(Fte), target_names=["no mask", "mask"], digits=3))
MODELS_DIR.mkdir(exist_ok=True)
joblib.dump(search.best_estimator_, KNN_PATH)
print("saved ->", KNN_PATH)
