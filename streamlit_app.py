"""
Streamlit GUI for People Counter and Tracker
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from pathlib import Path
import time
from ultralytics import YOLO
from sort import Sort
import math

from utils import corner_rect, put_text_rect, get_coco_class_names, setup_video_writer
import config

import torch

from face_pipeline.pipeline import FacePipeline
from face_pipeline.face_config import FacePipelineConfig


# Page configuration
st.set_page_config(
    page_title="People Counter & Tracker",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stButton > button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        border: none;
        border-radius: 0.5rem;
        padding: 0.5rem 1rem;
        font-size: 1rem;
    }
    .stButton > button:hover {
        background-color: #0d5a8a;
    }
</style>
""", unsafe_allow_html=True)




MODE_PEOPLE = "People Tracker + Counting"
MODE_FACE = "Face Detection + Recognition + Emotion"
MODE_ALL = "All Modules"


if 'yolo_model' not in st.session_state:
    st.session_state.yolo_model = None

if 'tracker' not in st.session_state:
    st.session_state.tracker = None

if 'face_pipeline' not in st.session_state:
    st.session_state.face_pipeline = None

# Face cache per video
if 'face_cache' not in st.session_state:
    st.session_state.face_cache = {}



# ------------------ YOLO MODEL LOADING ------------------ #
@st.cache_resource
def load_model():
    """Load YOLO model with caching and move to CPU/GPU."""
    try:
        device = 'cpu' #"cuda" if torch.cuda.is_available() else "cpu"
        print(f'[INFO] Using device: {device}')

        # Load model without device argument
        model = YOLO(config.MODEL_PATH)

        # Move to device
        model.to(device)

        print(f"[INFO] YOLO model loaded on {device.upper()}")
        return model
    except Exception as e:
        st.error(f"[ERROR] Failed to load YOLO model: {e}")
        return None



# Returns True if the object crosses the "up" counting line
def crosses_up_line(track_history, tid, y1, y2, line_y, tol=10):
    """
    track_history: dict mapping tid -> list of previous y-center positions
    tid: track ID
    y1, y2: current bounding box top and bottom
    line_y: Y-coordinate of the counting line
    tol: tolerance in pixels

    Returns True if the object crossed the line from below to above.
    """
    center_y = (y1 + y2) // 2

    if tid not in track_history:
        track_history[tid] = []

    track_history[tid].append(center_y)

    # Check if object crossed the line
    if len(track_history[tid]) >= 2:
        if track_history[tid][-2] > line_y + tol and center_y <= line_y + tol:
            return True

    return False


# Similarly for down line
def crosses_down_line(track_history, tid, y1, y2, line_y, tol=10):
    center_y = (y1 + y2) // 2

    if tid not in track_history:
        track_history[tid] = []

    track_history[tid].append(center_y)

    if len(track_history[tid]) >= 2:
        if track_history[tid][-2] < line_y - tol and center_y >= line_y - tol:
            return True

    return False


def process_video(uploaded_file, mode):
    """
    Pipeline modes:
    MODE_FACE   -> Face Detection + Recognition + Emotion
    MODE_PEOPLE -> People Tracker + Counting
    MODE_ALL    -> All Modules
    """

    # Map mode to internal flags
    use_counting = mode in [MODE_PEOPLE, MODE_ALL]
    use_face_module = mode in [MODE_FACE, MODE_ALL]

    print("\n========== PIPELINE CONFIG ==========")
    print(f"Mode             : {mode}")
    print(f"use_counting     : {use_counting}")
    print(f"use_face_module  : {use_face_module}")
    print("=====================================\n")

    # ==================================================
    # TEMP FILE (Windows-safe)
    # ==================================================
    fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)

    track_history = {}  # tid -> list of y-center positions
    total_count_up = []
    total_count_down = []

    with open(tmp_path, "wb") as f:
        f.write(uploaded_file.read())

    try:
        # ==================================================
        # MODEL LOADING
        # ==================================================

        # ---------- FACE PIPELINE ----------
        if use_face_module:
            if "face_module" not in st.session_state:
                from face_pipeline.pipeline import FacePipeline
                from face_pipeline.face_config import FacePipelineConfig
                config_pipeline = FacePipelineConfig()
                config_pipeline.use_cuda = torch.cuda.is_available()
                pipeline = FacePipeline(config_pipeline)

                # Load existing embeddings from DB
                from face_pipeline.recognition.database import load_face_database
                pipeline.known_embeddings = load_face_database("face_db")

                st.session_state.face_module = pipeline

            if st.session_state.face_module is None:
                raise RuntimeError("Face pipeline failed to load")

            print("[OK] Face pipeline ready")
        else:
            print("[INFO] Face pipeline disabled")

        # ---------- YOLO ----------
        if use_counting:
            if "model" not in st.session_state or st.session_state.model is None:
                print("[INFO] Loading YOLO model ...")
                st.session_state.model = load_model()

            if st.session_state.model is None:
                raise RuntimeError("YOLO model failed to load")

            print("[OK] YOLO model ready")
        else:
            print("[INFO] YOLO disabled")

        # ==================================================
        # PIPELINE MODE
        # ==================================================
        pipeline_mode = mode
        print(f"[PIPELINE] Active mode → {pipeline_mode}")

        # ==================================================
        # HELPERS
        # ==================================================
        class_names = get_coco_class_names() if use_counting else []
        tracker = (
            Sort(
                max_age=config.MAX_AGE,
                min_hits=config.MIN_HITS,
                iou_threshold=config.IOU_THRESHOLD
            ) if use_counting else None
        )

        # Reset face cache per video
        if use_face_module:
            st.session_state.face_cache = {}

        # ==================================================
        # VIDEO IO
        # ==================================================
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise RuntimeError("Failed to open video")

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        output_path = "output_processed.mp4"
        out = setup_video_writer(output_path, w, h, fps)

        # ==================================================
        # STATE
        # ==================================================
        frame_idx = 0
        faces_per_frame = []
        preview_frames = []

        progress = st.progress(0.0)
        status = st.empty()

        # ==================================================
        # MAIN LOOP
        # ==================================================
        while cap.isOpened():
            ok, frame_bgr = cap.read()
            if not ok:
                break

            frame_idx += 1
            progress.progress(frame_idx / max(total_frames, 1))
            status.text(f"Frame {frame_idx}/{total_frames}")

            faces_this_frame = []

            # ===============================
            # FACE ONLY
            # ===============================
            if pipeline_mode == MODE_FACE:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                faces_results = st.session_state.face_module.process_frame(frame_rgb)

                for f in faces_results:
                    face_info = {
                        "bbox": f.bbox,
                        "name": f.identity or "Unknown",
                        "similarity": f.similarity,
                        "emotion": getattr(f, "emotion", None)
                    }
                    x1, y1, x2, y2 = face_info["bbox"]
                    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    label = face_info.get("name", "Unknown")
                    emotion = face_info.get("emotion")
                    if emotion:
                        label += f" | {emotion.label} ({emotion.score*100:.1f}%)"
                    cv2.putText(frame_bgr, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                    faces_this_frame.append(face_info)

            # ===============================
            # YOLO (People Tracker + Counting)
            # ===============================
            if pipeline_mode in [MODE_PEOPLE, MODE_ALL]:
                detections = np.empty((0, 5))

                results = st.session_state.model(frame_bgr, stream=True)
                for r in results:
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        cls = int(box.cls[0])
                        if class_names[cls] == config.TARGET_CLASS and conf > config.CONFIDENCE_THRESHOLD:
                            detections = np.vstack((detections, [x1, y1, x2, y2, conf]))

                tracks = tracker.update(detections) if detections.size else []

                # Counting
                for x1, y1, x2, y2, tid in tracks:
                    if crosses_up_line(track_history, tid, y1, y2, line_y=config.LIMITS_UP[1], tol=config.LINE_TOLERANCE):
                        total_count_up.append(tid)
                    if crosses_down_line(track_history, tid, y1, y2, line_y=config.LIMITS_DOWN[1], tol=config.LINE_TOLERANCE):
                        total_count_down.append(tid)

                # Draw tracks
                for x1, y1, x2, y2, tid in tracks:
                    x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                    w_box, h_box = x2 - x1, y2 - y1
                    corner_rect(frame_bgr, (x1, y1, w_box, h_box))
                    put_text_rect(frame_bgr, f"ID {int(tid)}", (x1, y1 - 5))

                    # ===============================
                    # YOLO + FACE
                    # ===============================
                    if pipeline_mode == MODE_ALL:
                        roi_bgr = frame_bgr[y1:y2, x1:x2]
                        if roi_bgr.size == 0:
                            continue

                        need_infer = frame_idx % config.FACE_FRAME_INTERVAL == 0 or tid not in st.session_state.face_cache

                        if need_infer:
                            roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
                            faces_results = st.session_state.face_module.process_frame(roi_rgb)
                            if faces_results:
                                f = faces_results[0]
                                st.session_state.face_cache[tid] = {
                                    "bbox": f.bbox,
                                    "name": f.identity or "Unknown",
                                    "similarity": f.similarity,
                                    "emotion": getattr(f, "emotion", None)
                                }

                        face = st.session_state.face_cache.get(tid)
                        if face:
                            fx1, fy1, fx2, fy2 = face["bbox"]
                            fx1, fy1, fx2, fy2 = fx1 + x1, fy1 + y1, fx2 + x1, fy2 + y1
                            cv2.rectangle(frame_bgr, (fx1, fy1), (fx2, fy2), (255, 0, 0), 2)
                            label = face.get("name", "Unknown")
                            emotion = face.get("emotion", None)
                            if emotion:
                                label += f" | {emotion.label} ({emotion.score*100:.1f}%)"
                            cv2.putText(frame_bgr, label, (fx1, fy1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                            faces_this_frame.append(face)

            faces_per_frame.append(faces_this_frame)
            out.write(frame_bgr)

            if frame_idx % 30 == 0:
                preview_frames.append(frame_bgr.copy())

        # ==================================================
        # CLEANUP
        # ==================================================
        cap.release()
        out.release()
        print("[DONE] Processing finished successfully")

        return {
            "output_path": output_path,
            "total_frames": total_frames,
            "count_up": len(total_count_up),
            "count_down": len(total_count_down),
            "face_count": sum(len(f) for f in faces_per_frame),
            "pipeline": pipeline_mode,
            "preview_frames": preview_frames[:5],
        }, "SUCCESS"

    except Exception as e:
        print("[ERROR]", e)
        return None, str(e)




def main():
    """Main Streamlit app."""

    # Initialize session_state variables
    if "results" not in st.session_state:
        st.session_state.results = None
    if "processing" not in st.session_state:
        st.session_state.processing = False

    # Header
    st.markdown('<h1 class="main-header">👥 People Counter & Tracker</h1>', unsafe_allow_html=True)

    # Sidebar for configuration
    st.sidebar.header("⚙️ Configuration")

    # Mode selection
    mode = st.sidebar.selectbox(
        "Select Mode",
        [MODE_PEOPLE, MODE_FACE, MODE_ALL],
        help="Select processing mode"
    )

    # Derive flags from mode
    use_counting = mode in [MODE_PEOPLE, MODE_ALL]
    use_face_module = mode in [MODE_FACE, MODE_ALL]

    # Model settings
    st.sidebar.subheader("Model Settings")
    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.1,
        max_value=1.0,
        value=getattr(config, "CONFIDENCE_THRESHOLD", 0.5),
        step=0.1,
        help="Minimum confidence for person detection"
    )

    # Tracking settings
    if use_counting:
        st.sidebar.subheader("Tracking Settings")
        max_age = st.sidebar.slider("Max Age", 5, 50, getattr(config, "MAX_AGE", 10))
        min_hits = st.sidebar.slider("Min Hits", 1, 10, getattr(config, "MIN_HITS", 3))

    # Face module settings
    if use_face_module:
        st.sidebar.subheader("Face Module Settings")
        face_confidence = st.sidebar.slider(
            "Face Confidence Threshold",
            0.1, 1.0,
            getattr(config, "FACE_CONFIDENCE_THRESHOLD", 0.5),
            0.05
        )
        face_interval = st.sidebar.slider(
            "Face Detection Interval (frames)",
            1, 30,
            getattr(config, "FACE_FRAME_INTERVAL", 5)
        )
        config.FACE_CONFIDENCE_THRESHOLD = face_confidence
        config.FACE_FRAME_INTERVAL = face_interval

    # Counting line settings
    if use_counting:
        st.sidebar.subheader("Counting Line Settings")
        col1, col2 = st.sidebar.columns(2)
        with col1:
            up_x1 = st.number_input("Up Line X1", value=config.LIMITS_UP[0])
            up_y1 = st.number_input("Up Line Y1", value=config.LIMITS_UP[1])
        with col2:
            up_x2 = st.number_input("Up Line X2", value=config.LIMITS_UP[2])
            up_y2 = st.number_input("Up Line Y2", value=config.LIMITS_UP[3])
        col3, col4 = st.sidebar.columns(2)
        with col3:
            down_x1 = st.number_input("Down Line X1", value=config.LIMITS_DOWN[0])
            down_y1 = st.number_input("Down Line Y1", value=config.LIMITS_DOWN[1])
        with col4:
            down_x2 = st.number_input("Down Line X2", value=config.LIMITS_DOWN[2])
            down_y2 = st.number_input("Down Line Y2", value=config.LIMITS_DOWN[3])
        line_tolerance = st.sidebar.slider("Line Tolerance", 5, 50, getattr(config, "LINE_TOLERANCE", 15))

    # Main content
    col1, col2 = st.columns([2, 1])

    with col1:
        st.header("📹 Video Upload")
        uploaded_file = st.file_uploader("Choose a video file", type=['mp4', 'avi', 'mov', 'mkv'])

        if uploaded_file is not None:
            if st.button("🚀 Process Video"):
                st.session_state.processing = True

                # Update config
                config.CONFIDENCE_THRESHOLD = confidence_threshold
                if use_counting:
                    config.MAX_AGE = max_age
                    config.MIN_HITS = min_hits
                    config.LIMITS_UP = [int(up_x1), int(up_y1), int(up_x2), int(up_y2)]
                    config.LIMITS_DOWN = [int(down_x1), int(down_y1), int(down_x2), int(down_y2)]
                    config.LINE_TOLERANCE = line_tolerance

                # Process video
                with st.spinner("Processing video..."):
                    results, message = process_video(uploaded_file, mode)

                st.session_state.processing = False
                st.session_state.results = results
                if results:
                    st.success(message)
                else:
                    st.error(message)

    with col2:
        st.header("📊 Results")
        results = st.session_state.results
        if results:
            col_metric1, col_metric2 = st.columns(2)
            with col_metric1:
                st.metric("Total Frames", results['total_frames'])
            with col_metric2:
                if use_counting:
                    st.metric("People Counted Up", results['count_up'])
                    st.metric("People Counted Down", results['count_down'])
                elif use_face_module:
                    st.metric("Faces Detected", results.get('face_count', "N/A"))
            if os.path.exists(results['output_path']):
                with open(results['output_path'], 'rb') as video_file:
                    st.download_button(
                        "📥 Download Processed Video",
                        data=video_file.read(),
                        file_name=f"processed_{uploaded_file.name}",
                        mime="video/mp4"
                    )
            if results['preview_frames']:
                st.subheader("🎬 Preview Frames")
                for i, frame in enumerate(results['preview_frames']):
                    st.image(frame, caption=f"Frame {i*30}", use_column_width=True)
        else:
            st.info("👆 Upload and process a video to see results here")


if __name__ == "__main__":
    main()
