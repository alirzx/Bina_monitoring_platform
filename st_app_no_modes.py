"""
Streamlit GUI for Unified People Tracking, Counting & Face Analytics
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import torch

from ultralytics import YOLO
from sort import Sort

from utils import corner_rect, put_text_rect, get_coco_class_names, setup_video_writer
import config

from face_pipeline.pipeline import FacePipeline
from face_pipeline.face_config import FacePipelineConfig
from face_pipeline.recognition.database import load_face_database


# ================== PAGE CONFIG ================== #
st.set_page_config(
    page_title="Unified Human Tracking Platform",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================== SESSION STATE ================== #
if "yolo_model" not in st.session_state:
    st.session_state.yolo_model = None

if "face_pipeline" not in st.session_state:
    fp_cfg = FacePipelineConfig()
    fp_cfg.use_cuda = torch.cuda.is_available()
    fp = FacePipeline(fp_cfg)
    fp.known_embeddings = load_face_database("face_db")
    st.session_state.face_pipeline = fp

if "face_cache" not in st.session_state:
    st.session_state.face_cache = {}   # track_id -> face result

if "results" not in st.session_state:
    st.session_state.results = None


# ================== LOAD YOLO ================== #
@st.cache_resource
def load_yolo():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(config.MODEL_PATH)
    model.to(device)
    return model


# ================== COUNTING HELPERS ================== #
def crosses_line(history, tid, y_center, line_y, direction, tol):
    if tid not in history:
        history[tid] = []

    history[tid].append(y_center)

    if len(history[tid]) < 2:
        return False

    prev, curr = history[tid][-2], history[tid][-1]

    if direction == "up":
        return prev > line_y + tol and curr <= line_y + tol
    else:
        return prev < line_y - tol and curr >= line_y - tol


# ================== MAIN PIPELINE ================== #
def process_video(uploaded_file):
    fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    with open(tmp_path, "wb") as f:
        f.write(uploaded_file.read())

    cap = cv2.VideoCapture(tmp_path)
    if not cap.isOpened():
        raise RuntimeError("Failed to open video")

    w, h = int(cap.get(3)), int(cap.get(4))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out = setup_video_writer("output_processed.mp4", w, h, fps)

    # models
    if st.session_state.yolo_model is None:
        st.session_state.yolo_model = load_yolo()

    tracker = Sort(
        max_age=config.MAX_AGE,
        min_hits=config.MIN_HITS,
        iou_threshold=config.IOU_THRESHOLD
    )

    class_names = get_coco_class_names()
    track_history = {}
    count_up, count_down = set(), set()

    frame_idx = 0
    preview_frames = []

    progress = st.progress(0.0)

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1
        progress.progress(frame_idx / max(total_frames, 1))

        detections = np.empty((0, 5))

        # ---------- YOLO DETECTION ----------
        results = st.session_state.yolo_model(frame, stream=True)
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                if class_names[cls] == config.TARGET_CLASS and conf > config.CONFIDENCE_THRESHOLD:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    detections = np.vstack((detections, [x1, y1, x2, y2, conf]))

        tracks = tracker.update(detections) if len(detections) else []

        # ---------- TRACK LOOP ----------
        for x1, y1, x2, y2, tid in tracks:
            x1, y1, x2, y2, tid = map(int, [x1, y1, x2, y2, tid])
            cy = (y1 + y2) // 2

            if crosses_line(track_history, tid, cy, config.LIMITS_UP[1], "up", config.LINE_TOLERANCE):
                count_up.add(tid)
            if crosses_line(track_history, tid, cy, config.LIMITS_DOWN[1], "down", config.LINE_TOLERANCE):
                count_down.add(tid)

            corner_rect(frame, (x1, y1, x2 - x1, y2 - y1))
            put_text_rect(frame, f"ID {tid}", (x1, y1 - 5))

            # ---------- FACE PIPELINE ----------
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            run_face = (
                tid not in st.session_state.face_cache
                or frame_idx % config.FACE_FRAME_INTERVAL == 0
            )

            if run_face:
                roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                faces = st.session_state.face_pipeline.process_frame(roi_rgb)
                if faces:
                    st.session_state.face_cache[tid] = faces[0]

            face = st.session_state.face_cache.get(tid)
            if face:
                fx1, fy1, fx2, fy2 = face.bbox
                fx1 += x1; fx2 += x1
                fy1 += y1; fy2 += y1

                cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (255, 0, 0), 2)

                label = face.identity or "Unknown"
                if face.emotion:
                    label += f" | {face.emotion.label} ({face.emotion.score*100:.1f}%)"

                cv2.putText(frame, label, (fx1, fy1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        out.write(frame)

        if frame_idx % 30 == 0:
            preview_frames.append(frame.copy())

    cap.release()
    out.release()

    return {
        "output_path": "output_processed.mp4",
        "total_frames": total_frames,
        "count_up": len(count_up),
        "count_down": len(count_down),
        "preview_frames": preview_frames[:5]
    }


# ================== STREAMLIT UI ================== #
def main():
    st.markdown("<h1 style='text-align:center'>👥 Unified Human Tracking Platform</h1>", unsafe_allow_html=True)

    st.sidebar.header("⚙️ Settings")

    config.CONFIDENCE_THRESHOLD = st.sidebar.slider(
        "Detection Confidence", 0.1, 1.0, config.CONFIDENCE_THRESHOLD, 0.05
    )
    config.MAX_AGE = st.sidebar.slider("Tracker Max Age", 5, 50, config.MAX_AGE)
    config.MIN_HITS = st.sidebar.slider("Tracker Min Hits", 1, 10, config.MIN_HITS)
    config.FACE_FRAME_INTERVAL = st.sidebar.slider("Face Interval (frames)", 1, 30, config.FACE_FRAME_INTERVAL)

    uploaded_file = st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv"])

    if uploaded_file and st.button("🚀 Process"):
        with st.spinner("Processing..."):
            st.session_state.results = process_video(uploaded_file)

    if st.session_state.results:
        r = st.session_state.results
        st.metric("Frames", r["total_frames"])
        st.metric("Count Up", r["count_up"])
        st.metric("Count Down", r["count_down"])

        with open(r["output_path"], "rb") as f:
            st.download_button("Download Video", f.read(), "processed.mp4")

        for i, frame in enumerate(r["preview_frames"]):
            st.image(frame, caption=f"Preview {i}")


if __name__ == "__main__":
    main()
