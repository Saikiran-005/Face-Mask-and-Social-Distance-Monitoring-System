# SentinelAI – Mask & Social-Distancing Monitor (OpenCV · CNN · KNN)

Replaces the original React + Gemini app. Nothing is "simulated by an LLM" any more:
every number on the dashboard comes from a real image-processing pipeline.

| Stage | Technique |
|---|---|
| Person detection | OpenCV DNN SSD face detector (res10), Haar cascade fallback |
| Mask classification | **CNN** (PyTorch, 3 conv blocks) and/or **KNN** (HOG + HSV-histogram features → scale → PCA → KNN) |
| Distance estimation | Pinhole-camera model: depth from face width, ground-plane Euclidean distance |
| Compliance | Rule engine (same Compliant / Non-Compliant / Critical rules as your Gemini prompt) |
| UI | Streamlit: Dashboard, Input Feed, Data Logs, Settings |

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tools/download_models.py                         # one-time, ~10 MB face detector
```

## Dataset (needed for real accuracy)
Download a labelled face-mask dataset (e.g. Kaggle "Face Mask Detection" by Omkar Gurav – ~7.5k images) and arrange:
```
dataset/with_mask/*.jpg
dataset/without_mask/*.jpg
```
Just to smoke-test the code, `python tools/make_demo_dataset.py` makes a synthetic cartoon set
(models trained on it will NOT work on real photos).

## Train & compare
```bash
python train_knn.py          # tunes k and PCA size with 5-fold CV
python train_cnn.py          # early stopping, augmentation; GPU used automatically
python evaluate.py           # KNN vs CNN vs ensemble on the same held-out test split
```

## Run
```bash
streamlit run app.py                                  # dashboard
python live.py --source 0 --model ensemble --log-every 10   # webcam; q to quit
```

## How distance works (and its limits)
`Z = f·W_face / w_px`, `X = (cx − W/2)·Z / f`; distance = √(ΔX² + ΔZ²).
`f` comes from the camera's horizontal FOV (Settings; ~66° for most webcams/phones) and W_face is assumed 15 cm.
It is an estimate: accuracy drops for tilted heads, children, wide-angle lenses and very distant faces.
Calibrate FOV with a photo taken at a known distance for better results.

## Mapping from the old project
| Old | New |
|---|---|
| `services/geminiService.ts` | `sentinel/pipeline.py` |
| `constants.ts` SYSTEM_INSTRUCTION | `sentinel/compliance.py` |
| `constants.ts` MOCK_DATA | `sentinel/storage.py` `seed_demo()` (optional button) |
| `components/*.tsx` | `app.py` pages |
| API key / model picker | Settings: classifier, detector, FOV, thresholds |
