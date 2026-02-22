"""
Streamlit GUI for People Counter, Face Recognition, and Action Recognition
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import logging
import sys
from pathlib import Path
from ultralytics import YOLO
from sort import Sort
import time

# Import utility functions
from utils import (
    corner_rect,
    put_text_rect,
    get_coco_class_names,
    setup_video_writer,
    draw_face_info,
    draw_action_info,
    draw_person_info,          # NEW: draws person bounding box + ID
)
import config
import torch
from face_pipeline.pipeline import FacePipeline
from face_pipeline.face_config import FacePipelineConfig
from action_recognition.har_module import HARModule

# ------------------------------------------------------------------
# Logging configuration (professional, structured)
# ------------------------------------------------------------------
LOG_FORMAT = "%(asctime)s.%(msecs)03d [%(levelname)s] %(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
logging.basicConfig(
    level=logging.INFO,
    format=LOG_FORMAT,
    datefmt=DATE_FORMAT,
    handlers=[logging.StreamHandler(sys.stdout)]  # ensure logs appear in Streamlit
)
logger = logging.getLogger("JailReporter")

# ------------------------------------------------------------------
# Page configuration & styling
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Jail Reporter - AI Vision Platform",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a sleek UI
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 600;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stButton > button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        border: none;
        border-radius: 0.5rem;
        padding: 0.5rem 1rem;
        font-size: 1rem;
        font-weight: 500;
        transition: background-color 0.2s;
    }
    .stButton > button:hover {
        background-color: #0d5a8a;
    }
    .css-1aumxhk {
        background-color: #f9f9f9;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Mode definitions
# ------------------------------------------------------------------
MODE_PEOPLE = "People Tracker + Counting"
MODE_FACE = "Face Detection + Recognition + Emotion"
MODE_ACTION = "Action Recognition"
MODE_ALL = "All Modules (People + Face + Action)"

# ------------------------------------------------------------------
# Session state initialization
# ------------------------------------------------------------------
if 'yolo_model' not in st.session_state:
    st.session_state.yolo_model = None
if 'tracker' not in st.session_state:
    st.session_state.tracker = None
if 'face_pipeline' not in st.session_state:
    st.session_state.face_pipeline = None
if 'face_cache' not in st.session_state:
    st.session_state.face_cache = {}
if 'har_module' not in st.session_state:
    st.session_state.har_module = None
if 'har_cache' not in st.session_state:
    st.session_state.har_cache = {}

# ------------------------------------------------------------------
# YOLO model loader (cached)
# ------------------------------------------------------------------
from utils import get_device
@st.cache_resource
def load_model():
    try:
        device = get_device(config.DEVICE)   # <-- use config
        logger.info(f"Initializing YOLO model on device: {device}")
        model = YOLO(config.MODEL_PATH)
        model.to(device)
        logger.info(f"YOLO model loaded successfully on {device}")
        return model
    except Exception as e:
        logger.exception("YOLO model loading failed")
        st.error(f"Failed to load YOLO model: {e}")
        return None

# ------------------------------------------------------------------
# Line‑crossing helpers (unchanged logic, but with logging added)
# ------------------------------------------------------------------
def crosses_up_line(track_history, tid, y1, y2, line_y, tol=10, frame_idx=None):
    center_y = (y1 + y2) // 2
    if tid not in track_history:
        track_history[tid] = []
    track_history[tid].append(center_y)
    if len(track_history[tid]) >= 2:
        if track_history[tid][-2] > line_y + tol and center_y <= line_y + tol:
            if frame_idx is not None:
                logger.info(f"COUNT UP: track {tid} crossed upper line at frame {frame_idx}")
            return True
    return False

def crosses_down_line(track_history, tid, y1, y2, line_y, tol=10, frame_idx=None):
    center_y = (y1 + y2) // 2
    if tid not in track_history:
        track_history[tid] = []
    track_history[tid].append(center_y)
    if len(track_history[tid]) >= 2:
        if track_history[tid][-2] < line_y - tol and center_y >= line_y - tol:
            if frame_idx is not None:
                logger.info(f"COUNT DOWN: track {tid} crossed lower line at frame {frame_idx}")
            return True
    return False

# ------------------------------------------------------------------
# Main video processing function
# ------------------------------------------------------------------
def process_video(uploaded_file, mode):
    """
    Process video according to selected mode.
    Returns (results_dict, message) on success, or (None, error_message) on failure.
    """
    # Determine active modules
    use_counting = mode in [MODE_PEOPLE, MODE_ALL]
    use_face = mode in [MODE_FACE, MODE_ALL]
    use_action = mode in [MODE_ACTION, MODE_ALL]

    logger.info("=" * 60)
    logger.info(f"Starting pipeline | mode={mode} | counting={use_counting} | face={use_face} | action={use_action}")
    logger.info("=" * 60)

    # Create temporary file for uploaded video
    fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    with open(tmp_path, "wb") as f:
        f.write(uploaded_file.read())
    logger.info(f"Temporary video file created: {tmp_path}")

    track_history = {}          # for counting
    total_count_up = []
    total_count_down = []

    try:
        # ------------------------------------------------------------------
        # Initialize modules (lazy loading)
        # ------------------------------------------------------------------
        # Face pipeline
        if use_face:
            if "face_module" not in st.session_state or st.session_state.face_module is None:
                logger.info("Initializing Face pipeline...")
                cfg = FacePipelineConfig()
                cfg.use_cuda = (get_device(config.DEVICE) == 'cuda')   # <-- boolean based on device
                pipeline = FacePipeline(cfg)
                from face_pipeline.recognition.database import load_face_database
                pipeline.known_embeddings = load_face_database("face_db")
                st.session_state.face_module = pipeline
                logger.info("Face pipeline initialized, database loaded.")
            if st.session_state.face_module is None:
                raise RuntimeError("Face pipeline failed to load")
            logger.info("Face pipeline ready")
            # Reset face cache for this video
            st.session_state.face_cache = {}

        # YOLO for person detection (needed for counting or action)
        if use_counting or use_action:
            if "model" not in st.session_state or st.session_state.model is None:
                st.session_state.model = load_model()
            if st.session_state.model is None:
                raise RuntimeError("YOLO model failed to load")
            logger.info("YOLO model ready")

        # HAR module
        if use_action:
            if "har_module" not in st.session_state or st.session_state.har_module is None:
                logger.info("Initializing HAR module...")
                st.session_state.har_module = HARModule(
                    model_name=config.HAR_MODEL_NAME,
                    device=get_device(config.DEVICE)   # <-- use config
                )
                logger.info("HAR module initialized.")
            if st.session_state.har_module is None:
                raise RuntimeError("HAR module failed to load")
            logger.info("HAR module ready")
            st.session_state.har_cache = {}

        # ------------------------------------------------------------------
        # Setup: tracker, video capture, writer
        # ------------------------------------------------------------------
        class_names = get_coco_class_names() if (use_counting or use_action) else []
        tracker = Sort(
            max_age=config.MAX_AGE,
            min_hits=config.MIN_HITS,
            iou_threshold=config.IOU_THRESHOLD
        ) if (use_counting or use_action) else None

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise RuntimeError("Failed to open video")

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        output_path = "output_processed.mp4"
        out = setup_video_writer(output_path, w, h, fps)

        logger.info(f"Video properties: {w}x{h}, {fps} fps, {total_frames} frames")

        # ------------------------------------------------------------------
        # Processing loop
        # ------------------------------------------------------------------
        frame_idx = 0
        faces_per_frame = []
        actions_per_frame = []
        preview_frames = []

        progress = st.progress(0.0)
        status = st.empty()

        while cap.isOpened():
            ok, frame_bgr = cap.read()
            if not ok:
                break

            frame_idx += 1
            progress.progress(frame_idx / max(total_frames, 1))
            status.text(f"Frame {frame_idx}/{total_frames}")

            # Log progress every 100 frames
            if frame_idx % 20 == 0:
                logger.info(f"Processed {frame_idx}/{total_frames} frames")

            faces_this_frame = []
            actions_this_frame = []

            # ----- Person Detection (if needed) -----
            if use_counting or use_action:
                detections = np.empty((0, 5))
                results = st.session_state.model(frame_bgr, stream=True)
                for r in results:
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        cls = int(box.cls[0])
                        if class_names[cls] == config.TARGET_CLASS and conf > config.CONFIDENCE_THRESHOLD:
                            detections = np.vstack((detections, [x1, y1, x2, y2, conf]))
                            # Optional: log person detection (commented to avoid spam)
                            # logger.debug(f"Person detected: track candidate, conf={conf:.2f}")

                # Update tracker
                tracks = tracker.update(detections) if detections.size else []
                logger.debug(f"Frame {frame_idx}: {len(tracks)} active tracks")

                # Counting logic (only if use_counting)
                if use_counting:
                    for x1, y1, x2, y2, tid in tracks:
                        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                        if crosses_up_line(track_history, tid, y1, y2,
                                           config.LIMITS_UP[1], config.LINE_TOLERANCE, frame_idx):
                            total_count_up.append(tid)
                        if crosses_down_line(track_history, tid, y1, y2,
                                             config.LIMITS_DOWN[1], config.LINE_TOLERANCE, frame_idx):
                            total_count_down.append(tid)

                # ----- Process each track (drawing, face, action) -----
                for x1, y1, x2, y2, tid in tracks:
                    # Convert coordinates to integers for all operations
                    x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                    roi_bgr = frame_bgr[y1:y2, x1:x2]
                    if roi_bgr.size == 0:
                        continue

                    # ----- Face Processing (if use_face) -----
                    if use_face:
                        need_infer = (frame_idx % config.FACE_FRAME_INTERVAL == 0) or (tid not in st.session_state.face_cache)
                        if need_infer:
                            roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
                            face_results = st.session_state.face_module.process_frame(roi_rgb)
                            if face_results:
                                f = face_results[0]
                                st.session_state.face_cache[tid] = {
                                    "bbox": [int(coord) for coord in f.bbox],
                                    "name": f.identity or "Unknown",
                                    "similarity": f.similarity,
                                    "emotion": getattr(f, "emotion", None),
                                }
                                # Log face recognition result
                                emotion_str = f" emotion={f.emotion.label}({f.emotion.score:.2f})" if f.emotion else ""
                                logger.info(f"FACE [track {tid}, frame {frame_idx}]: {f.identity or 'Unknown'} (sim={f.similarity:.3f}){emotion_str}")
                        face_info = st.session_state.face_cache.get(tid)
                        if face_info:
                            draw_face_info(frame_bgr, face_info, x1, y1)
                            faces_this_frame.append(face_info)

                    # ----- Action Recognition (if use_action) -----
                    if use_action:
                        need_infer = (frame_idx % config.HAR_INFERENCE_INTERVAL == 0) or (tid not in st.session_state.har_cache)
                        if need_infer:
                            roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
                            action, conf, all_probs = st.session_state.har_module.predict(roi_rgb)
                            if conf >= config.HAR_CONFIDENCE_THRESHOLD:
                                st.session_state.har_cache[tid] = (action, conf, frame_idx)
                                # Log action recognition result
                                logger.info(f"ACTION [track {tid}, frame {frame_idx}]: {action} (conf={conf:.3f})")
                        action_info = st.session_state.har_cache.get(tid)
                        if action_info:
                            action, conf, _ = action_info
                            draw_action_info(frame_bgr, action, conf, x1, y1)
                            actions_this_frame.append({"action": action, "confidence": conf, "track_id": tid})

                    # ----- Draw Person Bounding Box and Track ID (always) -----
                    draw_person_info(frame_bgr, (x1, y1, x2-x1, y2-y1), int(tid))

            else:
                # If no detection needed (e.g., MODE_FACE only)
                if mode == MODE_FACE:
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    face_results = st.session_state.face_module.process_frame(frame_rgb)
                    for f in face_results:
                        face_info = {
                            "bbox": [int(coord) for coord in f.bbox],
                            "name": f.identity or "Unknown",
                            "similarity": f.similarity,
                            "emotion": getattr(f, "emotion", None)
                        }
                        draw_face_info(frame_bgr, face_info, offset_x=0, offset_y=0)
                        faces_this_frame.append(face_info)
                        # Log face detection (optional)
                        logger.debug(f"FACE [frame {frame_idx}]: {f.identity or 'Unknown'} at {f.bbox}")

            # Store per‑frame data for summary
            faces_per_frame.append(faces_this_frame)
            actions_per_frame.append(actions_this_frame)
            out.write(frame_bgr)

            # Collect preview frames every 30 frames
            if frame_idx % 30 == 0:
                preview_frames.append(frame_bgr.copy())

        # ------------------------------------------------------------------
        # Cleanup
        # ------------------------------------------------------------------
        cap.release()
        out.release()
        logger.info("Video processing finished successfully.")
        logger.info(f"Summary: {len(total_count_up)} up crosses, {len(total_count_down)} down crosses, "
                    f"{sum(len(f) for f in faces_per_frame)} faces, {sum(len(a) for a in actions_per_frame)} actions")

        return {
            "output_path": output_path,
            "total_frames": total_frames,
            "count_up": len(total_count_up),
            "count_down": len(total_count_down),
            "face_count": sum(len(f) for f in faces_per_frame),
            "action_count": sum(len(a) for a in actions_per_frame),
            "pipeline": mode,
            "preview_frames": preview_frames[:5],
        }, "SUCCESS"

    except Exception as e:
        logger.exception("Error during video processing")
        return None, str(e)
    



def process_webcam(mode):
    """
    Real‑time webcam processing with selected modules.
    Yields annotated frames to be displayed in Streamlit.
    """
    use_counting = mode in [MODE_PEOPLE, MODE_ALL]
    use_face = mode in [MODE_FACE, MODE_ALL]
    use_action = mode in [MODE_ACTION, MODE_ALL]

    logger.info("=" * 60)
    logger.info(f"Starting WEBCAM pipeline | mode={mode} | counting={use_counting} | face={use_face} | action={use_action}")
    logger.info("=" * 60)

    # Ensure models are loaded (same as in process_video)
    # Face pipeline
    if use_face and ("face_module" not in st.session_state or st.session_state.face_module is None):
        logger.info("Initializing Face pipeline for webcam...")
        cfg = FacePipelineConfig()
        cfg.use_cuda = (get_device(config.DEVICE) == 'cuda')
        pipeline = FacePipeline(cfg)
        from face_pipeline.recognition.database import load_face_database
        pipeline.known_embeddings = load_face_database("face_db")
        st.session_state.face_module = pipeline
        logger.info("Face pipeline ready")
        st.session_state.face_cache = {}

    # YOLO
    if (use_counting or use_action) and ("model" not in st.session_state or st.session_state.model is None):
        st.session_state.model = load_model()
        if st.session_state.model is None:
            raise RuntimeError("YOLO model failed to load")
        logger.info("YOLO model ready")

    # HAR
    if use_action and ("har_module" not in st.session_state or st.session_state.har_module is None):
        logger.info("Initializing HAR module for webcam...")
        st.session_state.har_module = HARModule(
            model_name=config.HAR_MODEL_NAME,
            device=get_device(config.DEVICE)
        )
        logger.info("HAR module ready")
        st.session_state.har_cache = {}

    # Open webcam
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    # Set lower resolution for faster processing (optional)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Prepare tracker and class names
    class_names = get_coco_class_names() if (use_counting or use_action) else []
    tracker = Sort(
        max_age=config.MAX_AGE,
        min_hits=config.MIN_HITS,
        iou_threshold=config.IOU_THRESHOLD
    ) if (use_counting or use_action) else None

    track_history = {}
    total_count_up = []
    total_count_down = []
    frame_idx = 0

    # Placeholder for video feed
    frame_placeholder = st.empty()
    stop_button = st.button("⏹️ Stop Webcam")

    while not stop_button:
        ret, frame_bgr = cap.read()
        if not ret:
            logger.error("Failed to grab frame")
            break

        frame_idx += 1
        # Limit processing rate if needed
        if frame_idx % 2 != 0:   # process every other frame to reduce load
            # still display the original frame? We'll display the processed one only when we process.
            # For simplicity, we'll process every frame and rely on FPS limit.
            pass

        # ----- Person Detection (if needed) -----
        if use_counting or use_action:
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

            # Counting logic
            if use_counting:
                for x1, y1, x2, y2, tid in tracks:
                    x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                    if crosses_up_line(track_history, tid, y1, y2,
                                       config.LIMITS_UP[1], config.LINE_TOLERANCE, frame_idx):
                        total_count_up.append(tid)
                    if crosses_down_line(track_history, tid, y1, y2,
                                         config.LIMITS_DOWN[1], config.LINE_TOLERANCE, frame_idx):
                        total_count_down.append(tid)

            # Process each track
            for x1, y1, x2, y2, tid in tracks:
                x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                roi_bgr = frame_bgr[y1:y2, x1:x2]
                if roi_bgr.size == 0:
                    continue

                # Face
                if use_face:
                    need_infer = (frame_idx % config.FACE_FRAME_INTERVAL == 0) or (tid not in st.session_state.face_cache)
                    if need_infer:
                        roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
                        face_results = st.session_state.face_module.process_frame(roi_rgb)
                        if face_results:
                            f = face_results[0]
                            st.session_state.face_cache[tid] = {
                                "bbox": [int(coord) for coord in f.bbox],
                                "name": f.identity or "Unknown",
                                "similarity": f.similarity,
                                "emotion": getattr(f, "emotion", None),
                            }
                    face_info = st.session_state.face_cache.get(tid)
                    if face_info:
                        draw_face_info(frame_bgr, face_info, x1, y1)

                # Action
                if use_action:
                    need_infer = (frame_idx % config.HAR_INFERENCE_INTERVAL == 0) or (tid not in st.session_state.har_cache)
                    if need_infer:
                        roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
                        action, conf, _ = st.session_state.har_module.predict(roi_rgb)
                        if conf >= config.HAR_CONFIDENCE_THRESHOLD:
                            st.session_state.har_cache[tid] = (action, conf, frame_idx)
                    action_info = st.session_state.har_cache.get(tid)
                    if action_info:
                        action, conf, _ = action_info
                        draw_action_info(frame_bgr, action, conf, x1, y1)

                # Draw person info always
                draw_person_info(frame_bgr, (x1, y1, x2-x1, y2-y1), int(tid))

        else:
            # MODE_FACE only – detect faces on full frame
            if mode == MODE_FACE:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                face_results = st.session_state.face_module.process_frame(frame_rgb)
                for f in face_results:
                    face_info = {
                        "bbox": [int(coord) for coord in f.bbox],
                        "name": f.identity or "Unknown",
                        "similarity": f.similarity,
                        "emotion": getattr(f, "emotion", None)
                    }
                    draw_face_info(frame_bgr, face_info, offset_x=0, offset_y=0)

        # Convert to RGB for display
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)

        # Small delay to control frame rate
        time.sleep(1.0 / config.WEBCAM_FPS_LIMIT)

    cap.release()
    logger.info("Webcam stopped.")





# ------------------------------------------------------------------
# Streamlit UI (updated with input source selection)
# ------------------------------------------------------------------
def main():
    if "results" not in st.session_state:
        st.session_state.results = None
    if "processing" not in st.session_state:
        st.session_state.processing = False

    st.markdown('<h1 class="main-header">👥 Jail Reporter AI Platform</h1>', unsafe_allow_html=True)

    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")

    # Input source selection
    input_source = st.sidebar.radio("Input Source", ["Upload Video", "Live Camera"])

    mode = st.sidebar.selectbox(
        "Select Mode",
        [MODE_PEOPLE, MODE_FACE, MODE_ACTION, MODE_ALL],
        help="Choose processing pipeline"
    )

    use_counting = mode in [MODE_PEOPLE, MODE_ALL]
    use_face = mode in [MODE_FACE, MODE_ALL]
    use_action = mode in [MODE_ACTION, MODE_ALL]

    # Model settings
    st.sidebar.subheader("Model Settings")
    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold",
        0.1, 1.0, config.CONFIDENCE_THRESHOLD, 0.1,
        help="Minimum confidence for person detection"
    )

    # Tracking settings
    if use_counting:
        st.sidebar.subheader("Tracking Settings")
        max_age = st.sidebar.slider("Max Age", 5, 50, config.MAX_AGE)
        min_hits = st.sidebar.slider("Min Hits", 1, 10, config.MIN_HITS)

    # Face settings
    if use_face:
        st.sidebar.subheader("Face Module Settings")
        face_confidence = st.sidebar.slider(
            "Face Confidence Threshold", 0.1, 1.0, config.FACE_CONFIDENCE_THRESHOLD, 0.05
        )
        face_interval = st.sidebar.slider(
            "Face Inference Interval (frames)", 1, 30, config.FACE_FRAME_INTERVAL
        )
        config.FACE_CONFIDENCE_THRESHOLD = face_confidence
        config.FACE_FRAME_INTERVAL = face_interval

    # Action settings
    if use_action:
        st.sidebar.subheader("Action Recognition Settings")
        har_confidence = st.sidebar.slider(
            "Action Confidence Threshold", 0.1, 1.0, config.HAR_CONFIDENCE_THRESHOLD, 0.05
        )
        har_interval = st.sidebar.slider(
            "Action Inference Interval (frames)", 1, 30, config.HAR_INFERENCE_INTERVAL
        )
        config.HAR_CONFIDENCE_THRESHOLD = har_confidence
        config.HAR_INFERENCE_INTERVAL = har_interval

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
        line_tolerance = st.sidebar.slider("Line Tolerance", 5, 50, config.LINE_TOLERANCE)

    # Main area
    col1, col2 = st.columns([2, 1])
    with col1:
        if input_source == "Upload Video":
            st.header("📹 Video Upload")
            uploaded_file = st.file_uploader("Choose a video file", type=['mp4', 'avi', 'mov', 'mkv'])

            if uploaded_file is not None:
                if st.button("🚀 Process Video"):
                    st.session_state.processing = True

                    # Update config with UI values
                    config.CONFIDENCE_THRESHOLD = confidence_threshold
                    if use_counting:
                        config.MAX_AGE = max_age
                        config.MIN_HITS = min_hits
                        config.LIMITS_UP = [int(up_x1), int(up_y1), int(up_x2), int(up_y2)]
                        config.LIMITS_DOWN = [int(down_x1), int(down_y1), int(down_x2), int(down_y2)]
                        config.LINE_TOLERANCE = line_tolerance

                    with st.spinner("Processing video..."):
                        results, message = process_video(uploaded_file, mode)

                    st.session_state.processing = False
                    st.session_state.results = results
                    if results:
                        st.success(message)
                    else:
                        st.error(message)
        else:  # Live Camera
            st.header("📸 Live Webcam Feed")
            st.write("Press the button to start live processing with the selected mode.")
            if st.button("▶️ Start Live Feed"):
                try:
                    process_webcam(mode)
                except Exception as e:
                    st.error(f"Webcam error: {e}")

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
                if use_face:
                    st.metric("Faces Detected", results.get('face_count', 0))
                if use_action:
                    st.metric("Actions Detected", results.get('action_count', 0))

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
            st.info("👆 Upload and process a video or start live feed to see results here")

if __name__ == "__main__":
    main()