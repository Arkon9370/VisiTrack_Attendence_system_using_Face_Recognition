# VisiTrack 🎯

> **Intelligent Face-Recognition Attendance System**
> Browser-based · Real-time · Privacy-first · Indian-face optimised

---

## Table of Contents

1. [Overview](#overview)
2. [Key Features](#key-features)
3. [Architecture](#architecture)
4. [Project Structure](#project-structure)
5. [Quick Start](#quick-start)
6. [Guided Registration Flow](#guided-registration-flow)
7. [Fine-Tuning on Custom Datasets](#fine-tuning-on-custom-datasets)
8. [Configuration](#configuration)
9. [Dataset Recommendations](#dataset-recommendations)
10. [Tech Stack](#tech-stack)
11. [Troubleshooting](#troubleshooting)
12. [Contributing](#contributing)
13. [License](#license)

---

## Overview

VisiTrack is a production-quality, browser-based attendance system that authenticates users via facial recognition — no tokens, cards, or passwords required. It runs entirely on your local machine and exposes a clean Gradio web interface accessible from any browser on your network.

Unlike simple single-photo systems, VisiTrack captures **7 guided photos** per user at registration (different angles, lighting conditions, with/without glasses), building a robust average embedding that dramatically reduces false rejections during daily use.

---

## Key Features

| Feature | Details |
|---|---|
| **Browser UI** | Gradio web app — no desktop app install needed |
| **Live Webcam** | Capture directly from browser via `getUserMedia` |
| **Guided Registration** | 7-step photo wizard (left/right/up/down/no-glasses/side-lit) |
| **Robust Embeddings** | Per-user mean of N embeddings → more stable than single-shot |
| **Login / Logout** | Full session lifecycle tracked per user |
| **Attendance CSV** | Daily `YYYY-MM-DD.csv` logs in `data/attendance_logs/` |
| **Dashboard** | Live view of active sessions, today's log, registered users |
| **Fine-tuning** | Optional script to retrain on Indian/custom datasets |
| **Modular Design** | `core/` package is UI-agnostic — easy to integrate elsewhere |

---

## Architecture

```
Browser (Gradio UI)
       │  webcam frames / button clicks
       ▼
   app.py  ──────────────────────────────────────────┐
       │                                             │
       ├── core/detector.py   (MTCNN face detection) │
       ├── core/embedder.py   (FaceNet / ResNet-V1)  │
       ├── core/database.py   (user store + images)  │
       └── core/auth.py       (verify + log)         │
                                                     │
   data/                                             │
       ├── registered_users/                         │
       │       └── ARJUN_SHARMA/                     │
       │               ├── ARJUN_SHARMA_001.png      │
       │               ├── ARJUN_SHARMA_002.png      │
       │               └── …                        │
       ├── embeddings/                               │
       │       └── ARJUN_SHARMA.pt  (512-d tensor)  │
       ├── attendance_logs/                          │
       │       └── 2024-10-27.csv                   │
       └── users.json                               │
```

### Face Recognition Pipeline

```
Raw webcam frame
      │
      ▼
MTCNN (face detection + alignment)
      │   160×160 px aligned crop
      ▼
InceptionResnetV1 pre-trained on VGGFace2
      │   512-d L2-normalised embedding
      ▼
Cosine similarity vs. stored embeddings
      │   threshold = 0.72 (configurable)
      ▼
AuthResult  →  LOGIN / LOGOUT event  →  CSV log
```

---

## Project Structure

```
visitrack/
├── app.py                     # Gradio web application (entry point)
├── requirements.txt           # Python dependencies
├── setup.py                   # Installable package config
│
├── core/                      # Business logic (UI-agnostic)
│   ├── __init__.py
│   ├── detector.py            # MTCNN face detection wrapper
│   ├── embedder.py            # FaceNet embedding generation
│   ├── database.py            # User registration & storage
│   ├── auth.py                # Login / logout / attendance logging
│   └── trainer.py             # Optional fine-tuning script
│
└── data/                      # Auto-created at runtime
    ├── users.json             # Registered user metadata
    ├── registered_users/      # Face images: <ID>_<serial>.png
    ├── embeddings/            # Mean embeddings: <ID>.pt
    └── attendance_logs/       # Daily CSVs: YYYY-MM-DD.csv
```

---

## Quick Start

### Prerequisites

- Python 3.10 or later
- A webcam connected to your computer
- (Optional) CUDA-capable GPU for faster inference

### 1 — Clone and install

```bash
git clone https://github.com/your-org/visitrack.git
cd visitrack
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2 — Launch the app

```bash
python app.py
```

Open your browser at **http://localhost:7860**.

### 3 — Register yourself

1. Navigate to the **Register** tab.
2. Enter your full name and click **Start Registration**.
3. Follow the 7-step webcam guide — the system will prompt you to:
   - Look straight ahead
   - Turn left / right
   - Tilt up / down
   - Remove glasses
   - Stand in different lighting
4. Click **Register** to save your profile.

### 4 — Login daily

Go to the **Login** tab, look at the camera, and click **Login**. That's it — your attendance is recorded automatically.

---

## Guided Registration Flow

The registration wizard captures 7 photos under different conditions.  
This makes the stored embedding far more robust than a single selfie.

| Step | Action | Why |
|------|--------|-----|
| 1 | Face camera straight | Baseline frontal embedding |
| 2 | Tilt left ~15° | Covers slight left-angle views |
| 3 | Tilt right ~15° | Covers slight right-angle views |
| 4 | Tilt up slightly | Covers elevated camera angles |
| 5 | Tilt down slightly | Covers laptop / low-camera scenarios |
| 6 | Remove glasses | Prevents glasses from causing mismatch |
| 7 | Different lighting | Adds lighting variation to the embedding |

All 7 embeddings are averaged and L2-normalised into a single **mean embedding** stored as `data/embeddings/<USER_ID>.pt`.  
Images are stored as `data/registered_users/<USER_ID>/<USER_ID>_001.png` … `<USER_ID>_007.png`.

---

## Fine-Tuning on Custom Datasets

The off-the-shelf VGGFace2 pre-trained model works well out of the box, but fine-tuning on Indian face datasets (or any dataset that better represents your users) can improve accuracy.

### Step 1 — Download a dataset

Recommended datasets:
- **Indian Face Dataset** — https://www.kaggle.com/datasets/aryankashyapnaveen/indian-face-dataset
- **LFW** — https://www.kaggle.com/datasets/jessicali9530/lfw-dataset
- **VGGFace2** — https://www.kaggle.com/datasets/hearstmobilesolutions/vggface

Organise the data in `ImageFolder` format:

```
my_dataset/
    Alice/
        img1.jpg
        img2.jpg
    Bob/
        img1.jpg
```

### Step 2 — Run the trainer

```bash
python -m core.trainer \
    --data_dir  /path/to/my_dataset \
    --output    data/facenet_finetuned.pth \
    --epochs    10 \
    --lr        5e-5
```

The trainer uses cosine-annealing LR scheduling and label-smoothing cross-entropy.  
A checkpoint is saved whenever training loss improves.

### Step 3 — The app picks it up automatically

When `data/facenet_finetuned.pth` exists, `app.py` loads it at startup — no extra config needed.

---

## Configuration

All tuneable knobs live in the relevant `core/` module:

| Parameter | Location | Default | Description |
|-----------|----------|---------|-------------|
| `DEFAULT_THRESHOLD` | `core/auth.py` | `0.72` | Min cosine similarity to accept login |
| `CAPTURE_STEPS` | `app.py` | 7 steps | Registration wizard steps |
| `PRETRAINED_WEIGHTS` | `core/embedder.py` | `"vggface2"` | Pre-trained backbone |
| `image_size` | `core/detector.py` | `160` | Face crop size fed to embedder |

---

## Dataset Recommendations

| Dataset | # Identities | Notes |
|---------|-------------|-------|
| [Indian Face Dataset](https://www.kaggle.com/datasets/aryankashyapnaveen/indian-face-dataset) | ~100 | Specifically Indian faces |
| [LFW](https://www.kaggle.com/datasets/jessicali9530/lfw-dataset) | 5 749 | Diverse, real-world conditions |
| [VGGFace2](https://www.kaggle.com/datasets/hearstmobilesolutions/vggface) | 9 131 | Large-scale, already pre-trained on |
| [MS-Celeb-1M](https://www.kaggle.com/datasets/greg115/celebrities-100k) | 100 000 | Massive, academic use |

For best results, mix VGGFace2 + Indian Face Dataset and fine-tune for 5–10 epochs.

---

## Tech Stack

| Component | Library | Version |
|-----------|---------|---------|
| Face detection | `facenet-pytorch` MTCNN | ≥ 2.5.3 |
| Face embedding | `facenet-pytorch` InceptionResnetV1 | ≥ 2.5.3 |
| Deep learning | PyTorch | ≥ 2.1 |
| Web UI | Gradio | ≥ 4.20 |
| Image I/O | Pillow | ≥ 10.0 |
| Numerics | NumPy | ≥ 1.24 |

---

## Troubleshooting

**"No face detected"** — Ensure the room is well-lit and your face fills at least 20% of the frame. Avoid strong back-lighting.

**"Login failed / low similarity"** — Re-register with better lighting coverage. Consider fine-tuning the model on a relevant dataset.

**Slow inference** — Install the CUDA version of PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cu121`. The app auto-detects GPU availability.

**Webcam not appearing** — Gradio requires browser camera permission. Click "Allow" when prompted. On Firefox, ensure `media.navigator.enabled` is `true` in `about:config`.

**Port already in use** — Change the port in `app.py`: `ui.launch(server_port=8080)`.

---

## Contributing

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/my-feature`.
3. Write clean, typed Python (PEP 8 + type hints).
4. Add or update tests in `tests/` where applicable.
5. Open a pull request with a clear description.

---

## License

MIT License — see `LICENSE` for details.
