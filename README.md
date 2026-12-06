# 🛡️ SentinelAI — Mask & Social-Distancing Monitor

A computer-vision system that looks at an image, video or webcam feed and reports **how many people are present, who is wearing a mask, how close people are to each other, and whether the scene is compliant**. Results are shown in a Streamlit dashboard and saved to a log.

Built with **OpenCV**, a **CNN** (PyTorch) and a **KNN** (scikit-learn). It started as a React + Gemini app; it has been rebuilt so that every number comes from real image processing rather than from an LLM.

---

## ✨ Features

- **Face / person detection** with OpenCV's pretrained SSD deep-network detector (Haar cascade as fallback)
- **Mask classification** with three interchangeable options: a **CNN**, a **KNN**, or an **ensemble** of both
- **Social-distance estimation** from face size using a pinhole-camera model
- **Rule-based compliance** status: `Compliant`, `Non-Compliant` or `Critical`
- **Annotated output**: face boxes, mask/no-mask labels, distance lines between people who are too close
- **Streamlit dashboard**: Dashboard, Input Feed (image / webcam snapshot / video), Data Logs, Settings
- **Live webcam mode** with FPS counter and optional automatic logging
- **Model comparison script** (KNN vs CNN vs ensemble on the same held-out test set)

---

## 🧠 How it works

```mermaid
flowchart LR
    A[Image / video / webcam] --> B[OpenCV face detector]
    B --> C[Face crops]
    C --> D1[KNN: HOG + HSV features]
    C --> D2[CNN: 64x64 RGB]
    D1 --> E[Mask probability]
    D2 --> E
    B --> F[Face width in pixels]
    F --> G[Depth + ground-plane distance]
    E --> H[Compliance rules]
    G --> H
    H --> I[Dashboard + CSV log]
```

| Stage | Technique |
|---|---|
| Person detection | OpenCV DNN SSD face detector (res10); Haar cascade fallback. One face = one person |
| Mask classification (KNN) | HOG shape features + HSV colour histogram of the lower face → StandardScaler → PCA → KNN (k tuned by 5-fold CV) |
| Mask classification (CNN) | 3 conv blocks (Conv → BatchNorm → ReLU → MaxPool) + dropout + dense head, trained with augmentation and early stopping |
| Distance estimation | `Z = f · W_face / w_px`, `X = (cx − W/2) · Z / f`, then Euclidean distance on the (X, Z) ground plane |
| Compliance | Plain-Python rule engine (`sentinel/compliance.py`) |

### Compliance rules

| Status | Condition |
|---|---|
| **Compliant** | Everyone has a mask **or** nobody is closer than the safe distance (default 2.0 m) |
| **Non-Compliant** | At least one person is unmasked **and** the closest pair is nearer than the safe distance |
| **Critical** | 3+ people, nobody masked, closest pair nearer than the critical distance (default 1.0 m) |

Enable **Strict mode** in Settings to also flag any unmasked person even when they are far from others.

---

## 📁 Project structure

```
sentinelai-cv/
├── app.py                  # Streamlit dashboard
├── live.py                 # Real-time webcam / video window
├── train_knn.py            # Train + tune the KNN
├── train_cnn.py            # Train the CNN
├── evaluate.py             # Compare KNN vs CNN vs ensemble
├── config.py               # Paths and default thresholds
├── requirements.txt
├── setup.bat / train.bat / run.bat    # Windows helper scripts
├── sentinel/
│   ├── detectors.py        # OpenCV face detection
│   ├── mask_knn.py         # KNN classifier + feature extraction
│   ├── mask_cnn.py         # CNN architecture + classifier
│   ├── distance.py         # Camera-model distance estimation
│   ├── compliance.py       # Rule engine
│   ├── pipeline.py         # End-to-end analysis + drawing
│   ├── storage.py          # CSV event log
│   └── dataset.py          # Dataset loading + train/val/test split
├── tools/
│   ├── download_models.py      # Fetch the face-detector weights
│   └── make_demo_dataset.py    # Synthetic dataset for smoke-testing only
├── dataset/                # You add: with_mask/ and without_mask/
├── models/                 # Trained models + detector weights (git-ignored)
└── logs/                   # events.csv + saved frames (git-ignored)
```

---

## 🚀 Installation

**Requirements:** Python **3.10 – 3.12** (developed on 3.12). Very new Python versions (e.g. 3.14) may lack prebuilt wheels for PyTorch, OpenCV or scikit-learn.

### Windows

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install torch
python tools/download_models.py
```

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install torch
python tools/download_models.py
```

> `torch` is only needed for the CNN. If you skip it, the KNN path still works end to end.
> OpenCV is pinned to **4.x** because 5.x no longer ships the Haar cascades or the Caffe model loader.

**Windows shortcut:** double-click `setup.bat`, then `train.bat`, then `run.bat`.

---

## 📦 Dataset

Training needs labelled face images in two folders:

```
dataset/
├── with_mask/       *.jpg / *.png
└── without_mask/    *.jpg / *.png
```

Any public face-mask dataset with this split works (for example the Kaggle "Face Mask Detection" dataset). Images are resized to 64×64 automatically.

To only check that the code runs, generate a **synthetic cartoon dataset**:

```bash
python tools/make_demo_dataset.py
```

> ⚠️ Models trained on the synthetic set score ~100 % because the data is trivial, and **will not work on real photos**.

---

## 🏋️ Training

```bash
python train_knn.py        # grid-searches k and PCA size with 5-fold CV
python train_cnn.py        # options: --epochs 20 --batch 64 --lr 0.001 --patience 4
python evaluate.py         # accuracy / precision / recall / F1 / confusion matrix
```

- Data is split once into **70 % train / 15 % validation / 15 % test** with a fixed seed, so every model is evaluated on the same unseen test set.
- Use `--limit N` on either training script to train on at most N images per class for a quick run.
- Trained models are saved to `models/mask_knn.joblib` and `models/mask_cnn.pt`.

---

## ▶️ Running

### Dashboard

```bash
streamlit run app.py
```

Opens at http://localhost:8501.

| Page | What it does |
|---|---|
| **Dashboard** | KPIs (average distance, total violations, people counted, compliance rate), compliance pie chart, people-per-event and distance-over-time charts. Has a **Load demo data** button when the log is empty |
| **Input Feed** | Upload an image, take a webcam snapshot, or process a video (every Nth frame). Shows the annotated frame and lets you save it to the log |
| **Data Logs** | Filterable event table, CSV download, saved annotated frames, clear-log button |
| **Settings** | Choose classifier (KNN / CNN / ensemble) and detector, camera field of view, face width, safe and critical distances, strict mode |

### Live webcam

```bash
python live.py --source 0 --model ensemble --log-every 10
```

| Option | Meaning |
|---|---|
| `--source` | Camera index (`0`) or a video file path |
| `--model` | `knn`, `cnn` or `ensemble` |
| `--log-every N` | Save an event every N seconds (0 = off) |
| `--strict` | Flag any unmasked person |
| `--location` | Label stored with log entries |

Press **q** to quit.

---

## ⚙️ Configuration

Defaults live in `config.py` and can be overridden in the app's Settings page.

| Setting | Default | Notes |
|---|---|---|
| Safe distance | 2.0 m | Below this, a pair counts as too close |
| Critical distance | 1.0 m | Used by the Critical rule |
| Real face width | 0.15 m | Average adult face width |
| Camera horizontal FOV | 66° | Typical webcam / phone; set it for your camera |

---

## ⚠️ Limitations

- **Distances are estimates.** They rely on an assumed face width and the camera's field of view, so accuracy drops with tilted heads, children, wide-angle lenses and very distant faces. Calibrate the FOV for your camera for best results.
- **People are counted by their faces.** Someone facing away, heavily occluded, or very small in the frame will be missed.
- **Mask accuracy depends on your training data.** Report your own numbers from `evaluate.py`; none are claimed here.
- The Haar fallback detects far fewer masked faces than the DNN detector — run `tools/download_models.py` to enable the DNN.
- This is a demonstration project, not a certified safety or medical system.

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: config` when running a `tools/` script | Update to the latest version of the scripts, or run `set PYTHONPATH=.` (Windows) / `export PYTHONPATH=.` first |
| `No trained mask model found` in the app | Run `train_knn.py` and/or `train_cnn.py` |
| Haar cascade / `cv2.data` / Caffe errors | Install OpenCV 4.x: `pip install "opencv-python<5"` |
| `No images in dataset/...` | Check the folder names are exactly `with_mask` and `without_mask` and that images are directly inside |
| `venv` or package install fails on a very new Python | Use Python 3.12 |
| CNN training is slow | Normal on CPU; use `--epochs` / `--limit`, or a CUDA GPU (used automatically) |

---

## 🧰 Tech stack

Python · OpenCV · PyTorch · scikit-learn · NumPy · pandas · Streamlit · Altair

---

## 📄 License

Add a license of your choice (e.g. MIT) before publishing.
