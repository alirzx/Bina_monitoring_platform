# Jail Reporter – AI Video Analytics Platform

**Jail Reporter** is a **modular, production-oriented AI video analytics platform** designed for **people tracking, line-based counting, face recognition, and emotion analysis** in surveillance, security, and forensic environments.

The system integrates **YOLO-based detection**, **multi-object tracking**, **face recognition with ArcFace**, and **emotion inference**, all orchestrated through **Streamlit-based operational dashboards** and CLI pipelines. It supports both **research workflows** and **real-world deployments**.

![Platform Overview](platform.png)
![Platform Overview](https://github.com/alirzx/Jail-Reporter-Service/blob/main/repo_img/project_diagram.jpg?raw=true)
---

## 🚀 Core Capabilities

### 🎯 People Detection, Tracking & Counting

* Real-time **person detection** using **YOLOv8**
* **Multi-object tracking** with persistent IDs (SORT-based)
* **Line-based counting** (bi-directional: up / down)
* Robust handling under occlusion and partial visibility
* Configurable thresholds and tracking parameters

---

### 🧑 Face Detection & Recognition

* Face detection and geometric alignment
* **ArcFace (512-D) embeddings**
* Offline **identity enrollment** into a local face database
* Online recognition with **cosine similarity**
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

---

## 📁 Repository Structure

```text
Jail_reporter/
│
├── st_app_no_modes.py        # Streamlit UI with merged pipelines (no modes)
├── streamlit_app.py          # Streamlit UI with selectable modes
├── run_app.py                # Streamlit launcher
│
├── people_counter.py         # CLI: tracking + counting
├── people_tracker.py         # CLI: tracking only
│
├── face_pipeline/            # Face & emotion subsystem
│   ├── recognition/          # ArcFace embeddings, matcher, enrollment
│   ├── pipeline.py           # End-to-end face & emotion inference
│   ├── models.py             # Face detection & embedding models
│   ├── alignment.py          # Face alignment utilities
│   ├── types.py              # Face-related type definitions
│   └── face_config.py        # FacePipelineConfig
│
├── samples/                  # Face samples (per identity)
├── face_db/                  # Stored embeddings (.npy)
│
├── utils.py                  # Video I/O, drawing, helpers
├── config.py                 # Global tracker & counter configuration
├── models/                   # YOLO, face, and emotion models
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## 📐 System Workflow & Architecture

The following diagram illustrates the **overall architecture**, showing how video frames are processed through detection, tracking, counting, face recognition, and emotion inference.

### Mermaid Diagram (GitHub-ready)

```mermaid
flowchart TD
    A[Video Source\n(Upload / File)] --> B[Frame Decoder]
    B --> C[YOLOv8 Detector\n(Person Detection)]
    C --> D[SORT Tracker\n(Assign Persistent IDs)]
    
    D --> E[Line-Based Counter\n(Up / Down)]
    D --> F[Face & Emotion Pipeline]
    
    F --> G[Face Detection & Alignment]
    G --> H[ArcFace Embeddings\n(Identity Recognition)]
    H --> I[Emotion Classification]
    
    E --> J[Visualization & Output]
    I --> J
    J --> K[Annotated Video / Streamlit Frames]
    
    subgraph CONFIG_DB[Configuration & Database]
        L[Global config.py\n(Tracker & Counting)]
        M[FacePipelineConfig\n(Thresholds / GPU)]
        N[Face Database\n(face_db)]
    end
    
    L --> C
    L --> D
    L --> E
    M --> F
    N --> H
```

**Diagram Highlights:**

* **Linear flow**: Video → Detection → Tracking → Counting → Output
* **Optional branch**: Face recognition + Emotion inference
* **Config & DB dependencies**: Global tracker & counter config, FacePipelineConfig, face_db
* Clear visualization of **data flow and module dependencies**

> **Pro Tip**: For offline documentation, export the diagram to PNG or SVG and include it as `docs/architecture.png`.

---

## 🛠 Installation

### 1️⃣ Environment Setup

```bash
python -m venv venv
# Linux / macOS
source venv/bin/activate
# Windows
venv\Scripts\activate
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

> GPU acceleration is optional; CPU execution is supported.

---

## ▶️ Usage

### 🌟 Streamlit Applications

* **Merged pipeline (no modes)**:

```bash
streamlit run st_app_no_modes.py
```

* **Original multi-mode app**:

```bash
streamlit run streamlit_app.py
```

**Features:**

* 📹 Video upload (MP4, AVI, MOV, MKV)
* 🧍 People tracking & counting
* 🧑 Face recognition overlay
* 😐 Emotion detection
* ⚙️ Parameter tuning at runtime
* 🖼 Preview annotated frames
* 📥 Download processed video

---

### 🖥 CLI Pipelines

* **People Tracking + Counting**:

```bash
python people_counter.py
```

* **Tracking Only**:

```bash
python people_tracker.py
```

Both assign consistent IDs and save annotated output videos.

---

## ⚙️ Configuration

### Global Tracker & Counting (`config.py`)

* Input/output paths
* YOLO model & confidence thresholds
* Tracker parameters (MAX_AGE, MIN_HITS)
* Counting lines coordinates and tolerance

### Face & Emotion (`FacePipelineConfig`)

```python
recognition_threshold = 0.9
embedding_size = 512
use_cuda = True
```

**Threshold guidance:**

| Threshold | Behavior                     |
| --------- | ---------------------------- |
| 0.6       | Very loose (not recommended) |
| 0.75      | Moderate                     |
| **0.9**   | **Strict / security-grade**  |
| 0.95      | Very strict (may miss faces) |

---

## 📤 Output

* Annotated videos (bounding boxes, IDs, lines, labels)
* Face & emotion overlays
* Frame previews (Streamlit)
* Console metrics

---

## 🔐 Design Principles

* Deterministic face embeddings
* Offline-first, secure operation
* Clear module separation
* Extensible architecture for future analytics modules

---

## 📌 Use Cases

* Jail & prison monitoring
* Secure facility analytics
* Forensic video analysis
* Behavioral monitoring & research
* AI-assisted surveillance systems

---

## 📄 License

Intended for **research and internal use**.

---

## 🤝 Acknowledgements

* Ultralytics YOLOv8
* ArcFace (InsightFace)
* Streamlit
* OpenCV

---

**Maintained as a modular AI video analytics system with production-grade design and integrated emotion recognition.**
