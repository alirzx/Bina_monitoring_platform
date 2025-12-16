
# Jail Reporter – AI Video Analytics Platform

**Jail Reporter** is a **modular, production-oriented AI video analytics platform** designed for **people tracking, line-based counting, face recognition, and emotion analysis** in surveillance, security, and forensic environments.

The system integrates **YOLO-based detection**, **multi-object tracking**, **face recognition with ArcFace**, and **emotion inference**, all orchestrated through **Streamlit-based operational dashboards** and CLI pipelines.
It is built to support both **research workflows** and **real-world deployments**.

![Platform Overview](platform.png)

---

## 🚀 Core Capabilities

### 🎯 People Detection, Tracking & Counting

* Real-time **person detection** using **YOLOv8**
* **Multi-object tracking** with persistent IDs (SORT-based)
* **Line-based counting** (bi-directional: up / down)
* Robust behavior under occlusion and partial visibility
* Configurable thresholds and tracking parameters

---

### 🧑 Face Detection & Recognition

* Face detection and geometric alignment
* **ArcFace (512-D) embeddings**
* Offline **identity enrollment** into a local face database
* Online face recognition using **cosine similarity**
* Unknown-face rejection via configurable thresholds
* Designed for **offline, secure environments**

---

### 😐 Emotion Analysis Module

The platform includes an **emotion inference pipeline** that operates on detected faces and complements identity recognition.

**Key characteristics:**

* Emotion prediction per detected face
* Works independently or alongside face recognition
* Emotion labels inferred from facial expressions
* Designed for **behavioral analysis and situational awareness**
* Can be enabled or disabled at runtime (Streamlit)

**Typical emotion categories include:**

* Neutral
* Happy
* Sad
* Angry
* Fear
* Surprise
* Disgust

> ⚠️ Emotion inference is **probabilistic and context-dependent**.
> It is intended for **analytics and research support**, not absolute judgment.

---

### 📊 Streamlit Operational Dashboards

The project provides **two Streamlit applications**:

1. **Multi-Mode Application (Legacy / Advanced)**

   * Multiple operational modes
   * Fine-grained control over individual pipelines
   * Useful for experimentation and debugging

2. **Merged-Pipeline Application (No-Modes)**

   * Unified processing workflow
   * Simplified operational experience
   * All analytics run in a single pipeline

Both applications support:

* Video upload and processing
* Runtime parameter tuning
* Module toggling
* Annotated frame previews
* Output video download

---


📐 System Workflow & Architecture

This platform is built around a unified video analytics pipeline, where multiple AI modules operate on a shared frame stream.
The design ensures modularity, reusability, and clear separation of concerns, while supporting both real-time UI operation and offline batch processing.

🔁 High-Level Processing Workflow

Video Input

Uploaded via Streamlit or read from disk (CLI)

Decoded frame-by-frame

Person Detection

YOLOv8 detects human bounding boxes

Confidence filtering applied

Multi-Object Tracking

SORT assigns persistent IDs

Handles occlusion and re-identification

Line-Based Counting (Optional)

Tracked IDs are evaluated against virtual lines

Directional counts updated (up / down)

Face & Emotion Analysis (Optional)

Face detection inside person regions

Face alignment

Parallel inference:

Identity recognition (ArcFace)

Emotion classification

Visualization & Output

Bounding boxes, IDs, names, emotions overlaid

Annotated video saved

Frames streamed to UI (if enabled)

🧠 System Architecture Diagram (Logical View)
                    ┌────────────────────┐
                    │   Video Source     │
                    │ (File / Streamlit) │
                    └─────────┬──────────┘
                              │
                              ▼
                  ┌───────────────────────┐
                  │   Frame Decoder        │
                  └─────────┬─────────────┘
                              │
                              ▼
                  ┌───────────────────────┐
                  │   YOLOv8 Detector      │
                  │   (Person Detection)   │
                  └─────────┬─────────────┘
                              │
                              ▼
                  ┌───────────────────────┐
                  │   Multi-Object Tracker │
                  │   (SORT / IDs)         │
                  └───────┬───────┬───────┘
                          │       │
          ┌───────────────┘       └───────────────┐
          ▼                                       ▼
┌───────────────────────┐           ┌───────────────────────┐
│ Line-Based Counter    │           │ Face & Emotion Pipeline│
│ (Up / Down Events)    │           │                       │
└─────────┬─────────────┘           │  ┌─────────────────┐ │
          │                           │  │ Face Detection │ │
          │                           │  └──────┬────────┘ │
          │                           │         ▼          │
          │                           │  ┌─────────────────┐ │
          │                           │  │ Face Alignment  │ │
          │                           │  └──────┬────────┘ │
          │                           │         ▼          │
          │                           │  ┌─────────────────┐ │
          │                           │  │ ArcFace Embed   │ │
          │                           │  └──────┬────────┘ │
          │                           │         ▼          │
          │                           │  ┌─────────────────┐ │
          │                           │  │ Emotion Model   │ │
          │                           │  └─────────────────┘ │
          │                           └──────────┬────────────┘
          │                                      │
          └───────────────┬──────────────────────┘
                          ▼
                ┌───────────────────────┐
                │ Visualization & Output│
                │ (Video / Streamlit)   │
                └───────────────────────┘

🧩 Module Responsibilities
Module	Responsibility
YOLOv8	Human detection
SORT	ID assignment & tracking
people_counter.py	Line-crossing logic
face_pipeline	Face detection, recognition, emotion
recognition/	Enrollment & identity matching
utils.py	Drawing, video I/O
streamlit_app.py	UI orchestration
st_app_no_modes.py	Unified pipeline execution
🛤 Execution Paths

The same pipeline supports multiple execution modes:

Streamlit UI

Interactive, real-time visualization

Parameter tuning and previews

Command-Line (CLI)

Batch processing

Deterministic, reproducible runs

All paths share the same core analytics modules, ensuring consistent results.

## 📁 Repository Structure

```text
Jail_reporter/
│
├── streamlit_app.py            # Main Streamlit app (multi-mode)
├── st_app_no_modes.py          # Unified pipeline Streamlit app
├── run_app.py                  # Streamlit launcher
│
├── people_counter.py           # CLI: tracking + line-based counting
├── people_tracker.py           # CLI: tracking only
│
├── face_pipeline/              # Face & emotion analytics subsystem
│   ├── pipeline.py             # End-to-end face/emotion pipeline
│   ├── models.py               # Face & emotion models
│   ├── alignment.py            # Face alignment utilities
│   ├── face_config.py          # Face pipeline configuration
│   ├── types.py                # Shared datatypes
│   └── recognition/            # Identity recognition
│       ├── database.py         # Face embedding storage
│       ├── enroll.py           # Identity enrollment
│       ├── enroll_per_samples.py
│       └── matcher.py          # Embedding matching logic
│
├── samples/                    # Face samples (per-identity folders)
├── test_samples/               # Testing samples
├── face_db/                    # Generated face embeddings database
│
├── models/                     # YOLO, ArcFace, emotion models
├── utils.py                    # Drawing, video I/O, helpers
├── sort.py                     # Tracking algorithm
├── config.py                   # Global tracking & counting config
│
├── Notebooks/                  # Research & experiments
├── requirements.txt            # Python dependencies
├── LICENSE
└── README.md
```

---

## 🛠 Installation

### 1️⃣ Create Virtual Environment

```bash
python -m venv venv
```

Activate:

```bash
# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

---

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

> GPU acceleration is optional.
> The system runs fully on CPU if CUDA is unavailable.

---

## ▶️ Usage

### 🌟 Streamlit (Recommended)

```bash
python run_app.py
```

or directly:

```bash
streamlit run streamlit_app.py
```

For the unified pipeline version:

```bash
streamlit run st_app_no_modes.py
```

---

### 🖥 Command-Line Pipelines

#### People Tracking + Counting

```bash
python people_counter.py
```

#### Tracking Only

```bash
python people_tracker.py
```

---

## 🧑 Face Recognition Workflow

### 1️⃣ Prepare Face Samples

```
samples/
├── person_001/
│   ├── img1.jpg
│   ├── img2.jpg
├── person_002/
│   ├── img1.jpg
```

Each directory represents **one identity**.

---

### 2️⃣ Enroll Identities

```bash
python face_pipeline/recognition/enroll.py
```

This process:

* Detects and aligns faces
* Generates **L2-normalized ArcFace embeddings**
* Stores them in `face_db/`

---

### 3️⃣ Runtime Recognition

* Faces detected per frame
* Embeddings generated
* Cosine similarity computed
* Best match above threshold → **recognized**
* Otherwise → **unknown**

---

## ⚙️ Configuration

### Global System (`config.py`)

* Input / output paths
* YOLO confidence thresholds
* Tracking parameters
* Line counting coordinates
* Visualization settings

---

### Face & Emotion Pipeline (`face_config.py`)

```python
recognition_threshold = 0.9
embedding_size = 512
use_cuda = False
enable_emotion = True
```

#### Recognition Threshold Guidance

| Threshold | Behavior                         |
| --------- | -------------------------------- |
| 0.6       | Very loose (not recommended)     |
| 0.75      | Moderate                         |
| **0.9**   | **Security-grade (recommended)** |
| 0.95      | Very strict                      |

---

## 📤 Outputs

* Annotated video (IDs, lines, faces, emotions)
* Streamlit frame previews
* Debug and metric logs

---

## 🔐 Design Principles

* Offline-first architecture
* No cloud dependency
* Deterministic face embeddings
* Clear separation of concerns
* Extensible pipeline design
* Research-friendly + production-ready

---

## 📌 Use Cases

* Jail & prison monitoring
* Secure facility surveillance
* Behavioral analysis
* Forensic video analytics
* AI research & prototyping

---

## 🧠 Developer Notes

* Face embeddings are **always normalized**
* Regenerate databases if model changes
* Emotion predictions are **context-sensitive**
* Thresholds depend on camera quality & lighting

---

## 📄 License

This project is intended for **research, academic, and internal use**.

---

## 🤝 Acknowledgements

* Ultralytics YOLOv8
* ArcFace / InsightFace
* Streamlit
* OpenCV

---

**Jail Reporter is maintained as a modular, extensible AI video analytics platform with production-grade design and research flexibility.**

---

If you want next:

* a **shorter public README + internal technical README**
* or **architecture diagrams**
* or **emotion module validation notes**

just say the word.
