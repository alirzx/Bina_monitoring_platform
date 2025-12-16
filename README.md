# Jail Reporter – AI Video Analytics Platform

A **production‑oriented computer vision and AI analytics system** for **people tracking, line‑based counting, and face recognition** in surveillance and forensic scenarios.

This repository brings together **YOLO‑based detection**, **multi‑object tracking**, **face recognition with ArcFace**, and a **Streamlit‑based operational UI**, structured as a modular, extensible Python codebase suitable for real‑world deployments.

![Project Banner](https://github.com/alirzx/Jail-Reporter-Service/blob/main/platform.png?raw=true)

---

## 🚀 Core Capabilities

### 🎯 People Detection, Tracking & Counting

* Real‑time **person detection** using **YOLOv8**
* **Multi‑object tracking** with persistent IDs
* **Line‑based counting** (up / down directions)
* Robust handling of occlusion and re‑identification

### 🧑 Face Recognition Pipeline

* Face detection and alignment
* **ArcFace (512‑D) embeddings**
* Offline **identity enrollment** into a face database
* Online recognition with **cosine similarity**
* Unknown‑face rejection using configurable thresholds

### 📊 Streamlit Operations Dashboard

* Upload and process videos
* Toggle modules (tracking, counting, face recognition)
* Real‑time parameter tuning
* Preview annotated frames
* Download processed outputs

### 🧠 Designed for Research & Production

* Modular architecture
* Config‑driven behavior
* GPU / CPU compatible
* Suitable for **security**, **jail monitoring**, and **forensic analytics**

---

## 📁 Repository Structure

```text
Jail_reporter/
│
├── streamlit_app.py          # Main Streamlit UI (recommended entrypoint)
├── run_app.py                # Helper launcher for Streamlit
│
├── people_counter.py         # CLI: tracking + line‑based counting
├── people_tracker.py         # CLI: tracking only
│
├── face_pipeline/            # Face detection & recognition subsystem
│   ├── detection/            # Face detection models & logic
│   ├── recognition/          # ArcFace embedding, matching, enrollment
│   ├── pipeline.py           # End‑to‑end face inference pipeline
│   └── config.py             # FacePipelineConfig
│
├── samples/                  # Face samples (per‑identity folders)
├── face_db/                  # Generated face embeddings database (.npy)
│
├── utils.py                  # Video I/O, drawing, helpers
├── config.py                 # Global tracking & counting configuration
│
├── models/                   # YOLO, ArcFace, face detection models
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## 🛠 Installation

### 1️⃣ Environment Setup

```bash
python -m venv venv
source venv/bin/activate  # Linux / macOS
venv\Scripts\activate     # Windows
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

> GPU acceleration is optional. The system runs on CPU by default.

---

## ▶️ Usage

### 🌟 Streamlit Application (Recommended)

```bash
python run_app.py
```

or

```bash
streamlit run streamlit_app.py
```

#### Available Features

* 📹 Video upload (MP4)
* 🧍 People tracking & counting
* 🧑 Face recognition overlay
* ⚙️ Runtime parameter control
* 🖼 Frame previews
* 📥 Download annotated videos

---

### 🖥 Command‑Line Execution

#### People Tracking + Counting

```bash
python people_counter.py
```

#### Tracking Only

```bash
python people_tracker.py
```

Both scripts:

* Detect and track people
* Assign consistent IDs
* Save annotated output video

---

## 🧑 Face Recognition Workflow

### 1️⃣ Prepare Samples

```
samples/
├── person_001/
│   ├── img1.jpg
│   ├── img2.jpg
├── person_002/
│   ├── img1.jpg
```

Each folder represents **one identity**.

---

### 2️⃣ Enroll Identities

Run the enrollment script to generate face embeddings:

```bash
python enroll_faces.py
```

This will:

* Detect faces
* Align them
* Generate **normalized ArcFace embeddings**
* Save them into `face_db/`

---

### 3️⃣ Recognition at Runtime

* Faces are detected per frame
* Embeddings are generated and normalized
* Cosine similarity is computed
* Best match above threshold → **recognized**
* Otherwise → **unknown**

---

## ⚙️ Configuration

### Global Tracking (`config.py`)

* Input / output paths
* YOLO parameters
* Tracker settings
* Counting line coordinates

### Face Recognition (`FacePipelineConfig`)

```python
recognition_threshold = 0.9
embedding_size = 512
use_cuda = False
```

#### Threshold Guidance

| Threshold | Behavior                              |
| --------- | ------------------------------------- |
| 0.6       | Very loose (not recommended)          |
| 0.75      | Moderate                              |
| **0.9**   | **Strict / security‑grade**           |
| 0.95      | Very strict (risk of false negatives) |

---

## 📤 Output

* Annotated video (bounding boxes, IDs, lines, labels)
* Frame previews (Streamlit)
* Console logs for debugging and metrics

---

## 🔐 Design Principles

* Deterministic face embeddings
* No cloud dependency
* Offline‑first processing
* Clear separation of concerns
* Extensible for future analytics modules

---

## 📌 Use Cases

* Jail & prison monitoring
* Secure facility access analysis
* Forensic video analytics
* Research on tracking & recognition
* AI‑assisted surveillance systems

---

## 🧠 Notes for Developers

* All face embeddings are **L2‑normalized**
* Old databases must be regenerated after embedding changes
* Threshold tuning depends on camera quality & lighting

---

## 📄 License

This project is intended for **research and internal use**.

---

## 🤝 Acknowledgements

* Ultralytics YOLOv8
* ArcFace (InsightFace)
* Streamlit
* OpenCV

---

**Maintained as a modular AI video analytics system with production‑grade design.**
