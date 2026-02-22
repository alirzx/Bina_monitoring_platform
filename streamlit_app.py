"""
Streamlit GUI for People Counter, Face Recognition, Action Recognition, and Behavior Analysis
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import logging
import sys
import time
from pathlib import Path
from ultralytics import YOLO
from sort import Sort

# Import utility functions
from utils import (
    corner_rect,
    put_text_rect,
    get_coco_class_names,
    setup_video_writer,
    draw_face_info,
    draw_action_info,
    draw_person_info,
    get_device,
)
import config
import torch
from face_pipeline.pipeline import FacePipeline
from face_pipeline.face_config import FacePipelineConfig
from action_recognition.har_module import HARModule
from behavior import TrackBuffer, RuleEngine, BehaviorDB, IncidentDetector

# ------------------------------------------------------------------
# Logging configuration
# ------------------------------------------------------------------
LOG_FORMAT = "%(asctime)s.%(msecs)03d [%(levelname)s] %(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
logging.basicConfig(
    level=logging.INFO,
    format=LOG_FORMAT,
    datefmt=DATE_FORMAT,
    handlers=[logging.StreamHandler(sys.stdout)]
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
if 'behavior_enabled' not in st.session_state:
    st.session_state.behavior_enabled = False

# ------------------------------------------------------------------
# YOLO model loader (cached)
# ------------------------------------------------------------------
@st.cache_resource
def load_model():
    try:
        device = get_device(config.DEVICE)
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
# Zone entry/exit helper
# ------------------------------------------------------------------
def check_zone_entry_exit(track_inside, tid, center_x, center_y, zone, frame_idx=None):
    """
    Checks whether a track has entered or exited the zone.
    track_inside: dict mapping track_id -> bool (previous inside status)
    zone: (x1, y1, x2, y2)
    Returns: (entered, exited) booleans.
    """
    inside = (zone[0] <= center_x <= zone[2] and zone[1] <= center_y <= zone[3])
    prev_inside = track_inside.get(tid, False)

    entered = False
    exited = False
    if inside and not prev_inside:
        entered = True
        if frame_idx:
            logger.info(f"ENTER: track {tid} entered zone at frame {frame_idx}")
    elif not inside and prev_inside:
        exited = True
        if frame_idx:
            logger.info(f"EXIT: track {tid} exited zone at frame {frame_idx}")

    track_inside[tid] = inside
    return entered, exited

# ------------------------------------------------------------------
# Video file processing
# ------------------------------------------------------------------
def process_video(uploaded_file, mode, use_behavior):
    use_counting = mode in [MODE_PEOPLE, MODE_ALL]
    use_face = mode in [MODE_FACE, MODE_ALL]
    use_action = mode in [MODE_ACTION, MODE_ALL]

    logger.info("=" * 60)
    logger.info(f"Starting pipeline | mode={mode} | counting={use_counting} | face={use_face} | action={use_action} | behavior={use_behavior}")
    logger.info("=" * 60)

    fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    with open(tmp_path, "wb") as f:
        f.write(uploaded_file.read())
    logger.info(f"Temporary video file created: {tmp_path}")

    # Zone counting state
    track_inside = {}          # track_id -> inside status
    total_enter = []            # track IDs that have entered
    total_exit = []             # track IDs that have exited

    # Behavior analysis state
    track_buffer = None
    rule_engine = None
    db = None
    incident_detector = None
    video_id = None

    try:
        # ------------------------------------------------------------------
        # Initialize modules
        # ------------------------------------------------------------------
        if use_face:
            if "face_module" not in st.session_state or st.session_state.face_module is None:
                logger.info("Initializing Face pipeline...")
                cfg = FacePipelineConfig()
                cfg.use_cuda = (get_device(config.DEVICE) == 'cuda')
                cfg.emotion_use_cuda = (get_device(config.DEVICE) == 'cuda')
                pipeline = FacePipeline(cfg)
                from face_pipeline.recognition.database import load_face_database
                pipeline.known_embeddings = load_face_database("face_db")
                st.session_state.face_module = pipeline
                logger.info("Face pipeline initialized, database loaded.")
            if st.session_state.face_module is None:
                raise RuntimeError("Face pipeline failed to load")
            logger.info("Face pipeline ready")
            st.session_state.face_cache = {}

        if use_counting or use_action:
            if "model" not in st.session_state or st.session_state.model is None:
                st.session_state.model = load_model()
            if st.session_state.model is None:
                raise RuntimeError("YOLO model failed to load")
            logger.info("YOLO model ready")

        if use_action:
            if "har_module" not in st.session_state or st.session_state.har_module is None:
                logger.info("Initializing HAR module...")
                st.session_state.har_module = HARModule(
                    model_name=config.HAR_MODEL_NAME,
                    device=get_device(config.DEVICE)
                )
                logger.info("HAR module initialized.")
            if st.session_state.har_module is None:
                raise RuntimeError("HAR module failed to load")
            logger.info("HAR module ready")
            st.session_state.har_cache = {}

        # Behavior modules
        if use_behavior:
            from behavior import TrackBuffer, RuleEngine, BehaviorDB, IncidentDetector
            track_buffer = TrackBuffer(maxlen=config.BEHAVIOR_BUFFER_SIZE)
            rule_engine = RuleEngine(config.BEHAVIOR_RULES_PATH)
            db = BehaviorDB(config.DATABASE_PATH)
            incident_detector = IncidentDetector()
            logger.info("Behavior modules initialized")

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

        # Insert video record if behavior enabled
        if db:
            video_id = db.insert_video(uploaded_file.name, fps, w, h, total_frames / fps)
            logger.info(f"Inserted video ID {video_id}")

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

            if frame_idx % 20 == 0:
                logger.info(f"Processed {frame_idx}/{total_frames} frames")

            faces_this_frame = []
            actions_this_frame = []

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
                logger.debug(f"Frame {frame_idx}: {len(tracks)} active tracks")

                # Zone counting
                if use_counting:
                    for x1, y1, x2, y2, tid in tracks:
                        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                        cx = (x1 + x2) // 2
                        cy = (y1 + y2) // 2
                        entered, exited = check_zone_entry_exit(
                            track_inside, tid, cx, cy,
                            (config.ZONE_X1, config.ZONE_Y1, config.ZONE_X2, config.ZONE_Y2),
                            frame_idx
                        )
                        if entered and tid not in total_enter:
                            total_enter.append(tid)
                        if exited and tid not in total_exit:
                            total_exit.append(tid)

                # Process each track
                for x1, y1, x2, y2, tid in tracks:
                    x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                    roi_bgr = frame_bgr[y1:y2, x1:x2]
                    if roi_bgr.size == 0:
                        continue

                    emotion_label = None
                    action_label = None

                    # Face processing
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
                                emotion_str = f" emotion={f.emotion.label}({f.emotion.score:.2f})" if f.emotion else ""
                                logger.info(f"FACE [track {tid}, frame {frame_idx}]: {f.identity or 'Unknown'} (sim={f.similarity:.3f}){emotion_str}")
                        face_info = st.session_state.face_cache.get(tid)
                        if face_info:
                            draw_face_info(frame_bgr, face_info, x1, y1)
                            faces_this_frame.append(face_info)
                            if face_info.get('emotion'):
                                emotion_label = face_info['emotion'].label

                    # Action processing
                    if use_action:
                        need_infer = (frame_idx % config.HAR_INFERENCE_INTERVAL == 0) or (tid not in st.session_state.har_cache)
                        if need_infer:
                            roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
                            action, conf, _ = st.session_state.har_module.predict(roi_rgb)
                            if conf >= config.HAR_CONFIDENCE_THRESHOLD:
                                st.session_state.har_cache[tid] = (action, conf, frame_idx)
                                logger.info(f"ACTION [track {tid}, frame {frame_idx}]: {action} (conf={conf:.3f})")
                        action_info = st.session_state.har_cache.get(tid)
                        if action_info:
                            action, conf, _ = action_info
                            draw_action_info(frame_bgr, action, conf, x1, y1)
                            actions_this_frame.append({"action": action, "confidence": conf, "track_id": tid})
                            action_label = action

                    # Update behavior buffer
                    if track_buffer:
                        track_buffer.add(tid, frame_idx, emotion=emotion_label, action=action_label)

                    draw_person_info(frame_bgr, (x1, y1, x2-x1, y2-y1), int(tid))

            else:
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
                        logger.debug(f"FACE [frame {frame_idx}]: {f.identity or 'Unknown'} at {f.bbox}")

            # ----- Behavior evaluation at interval -----
            if track_buffer and frame_idx % config.BEHAVIOR_INTERVAL == 0:
                for tid in track_buffer.all_tracks():
                    buf = track_buffer.get(tid)
                    if buf and len(buf) > 0:
                        behaviors = rule_engine.evaluate(buf)
                        for beh in behaviors:
                            # Insert into database (if we have track_id from DB, we'd need track DB ID)
                            # For now, we skip track insertion; can be added later.
                            if db and video_id:
                                # We need to associate behavior with track. We don't have a track DB id yet.
                                # Option: create a tracks table entry lazily when first behavior occurs.
                                # For simplicity, we'll skip track_id in behavior insertion for now.
                                # db.insert_behavior(track_db_id, video_id, beh)
                                pass
                            incident_detector.update([beh], frame_idx, video_id, db)

            # ----- Draw zone and counters if counting is enabled -----
            if use_counting:
                overlay = frame_bgr.copy()
                cv2.rectangle(overlay,
                             (config.ZONE_X1, config.ZONE_Y1),
                             (config.ZONE_X2, config.ZONE_Y2),
                             config.ZONE_COLOR, -1)
                cv2.addWeighted(overlay, 0.3, frame_bgr, 0.7, 0, frame_bgr)
                cv2.rectangle(frame_bgr,
                             (config.ZONE_X1, config.ZONE_Y1),
                             (config.ZONE_X2, config.ZONE_Y2),
                             config.ZONE_COLOR, 2)
                cv2.putText(frame_bgr, f"Enter: {len(total_enter)}",
                            config.COUNTER_POSITION_ENTER,
                            getattr(cv2, config.COUNTER_FONT),
                            config.COUNTER_SCALE,
                            config.ENTER_COUNTER_COLOR,
                            config.COUNTER_THICKNESS)
                cv2.putText(frame_bgr, f"Exit: {len(total_exit)}",
                            config.COUNTER_POSITION_EXIT,
                            getattr(cv2, config.COUNTER_FONT),
                            config.COUNTER_SCALE,
                            config.EXIT_COUNTER_COLOR,
                            config.COUNTER_THICKNESS)

            faces_per_frame.append(faces_this_frame)
            actions_per_frame.append(actions_this_frame)
            out.write(frame_bgr)

            if frame_idx % 30 == 0:
                preview_frames.append(frame_bgr.copy())

        cap.release()
        out.release()
        logger.info("Video processing finished successfully.")
        logger.info(f"Summary: {len(total_enter)} enters, {len(total_exit)} exits, "
                    f"{sum(len(f) for f in faces_per_frame)} faces, {sum(len(a) for a in actions_per_frame)} actions")

        return {
            "output_path": output_path,
            "total_frames": total_frames,
            "enter_count": len(total_enter),
            "exit_count": len(total_exit),
            "face_count": sum(len(f) for f in faces_per_frame),
            "action_count": sum(len(a) for a in actions_per_frame),
            "pipeline": mode,
            "preview_frames": preview_frames[:5],
        }, "SUCCESS"

    except Exception as e:
        logger.exception("Error during video processing")
        return None, str(e)

# ------------------------------------------------------------------
# Webcam processing (simplified; behavior integration similar)
# ------------------------------------------------------------------
def process_webcam(mode, use_behavior):
    use_counting = mode in [MODE_PEOPLE, MODE_ALL]
    use_face = mode in [MODE_FACE, MODE_ALL]
    use_action = mode in [MODE_ACTION, MODE_ALL]

    logger.info("=" * 60)
    logger.info(f"Starting WEBCAM pipeline | mode={mode} | counting={use_counting} | face={use_face} | action={use_action} | behavior={use_behavior}")
    logger.info("=" * 60)

    # Zone counting state
    track_inside = {}
    total_enter = []
    total_exit = []

    # Behavior state
    track_buffer = None
    rule_engine = None
    db = None
    incident_detector = None
    video_id = None

    # Ensure models are loaded
    if use_face and ("face_module" not in st.session_state or st.session_state.face_module is None):
        logger.info("Initializing Face pipeline for webcam...")
        cfg = FacePipelineConfig()
        cfg.use_cuda = (get_device(config.DEVICE) == 'cuda')
        cfg.emotion_use_cuda = (get_device(config.DEVICE) == 'cuda')
        pipeline = FacePipeline(cfg)
        from face_pipeline.recognition.database import load_face_database
        pipeline.known_embeddings = load_face_database("face_db")
        st.session_state.face_module = pipeline
        logger.info("Face pipeline ready")
        st.session_state.face_cache = {}

    if (use_counting or use_action) and ("model" not in st.session_state or st.session_state.model is None):
        st.session_state.model = load_model()
        if st.session_state.model is None:
            raise RuntimeError("YOLO model failed to load")
        logger.info("YOLO model ready")

    if use_action and ("har_module" not in st.session_state or st.session_state.har_module is None):
        logger.info("Initializing HAR module for webcam...")
        st.session_state.har_module = HARModule(
            model_name=config.HAR_MODEL_NAME,
            device=get_device(config.DEVICE)
        )
        logger.info("HAR module ready")
        st.session_state.har_cache = {}

    if use_behavior:
        from behavior import TrackBuffer, RuleEngine, BehaviorDB, IncidentDetector
        track_buffer = TrackBuffer(maxlen=config.BEHAVIOR_BUFFER_SIZE)
        rule_engine = RuleEngine(config.BEHAVIOR_RULES_PATH)
        db = BehaviorDB(config.DATABASE_PATH)
        incident_detector = IncidentDetector()
        logger.info("Behavior modules initialized for webcam")

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    class_names = get_coco_class_names() if (use_counting or use_action) else []
    tracker = Sort(
        max_age=config.MAX_AGE,
        min_hits=config.MIN_HITS,
        iou_threshold=config.IOU_THRESHOLD
    ) if (use_counting or use_action) else None

    frame_idx = 0
    frame_placeholder = st.empty()
    stop_button = st.button("⏹️ Stop Webcam")

    # For webcam, we can't insert video record easily (no filename, duration unknown).
    # We'll skip DB insertion for now.

    while not stop_button:
        ret, frame_bgr = cap.read()
        if not ret:
            logger.error("Failed to grab frame")
            break

        frame_idx += 1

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

            if use_counting:
                for x1, y1, x2, y2, tid in tracks:
                    x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    entered, exited = check_zone_entry_exit(
                        track_inside, tid, cx, cy,
                        (config.ZONE_X1, config.ZONE_Y1, config.ZONE_X2, config.ZONE_Y2),
                        frame_idx
                    )
                    if entered and tid not in total_enter:
                        total_enter.append(tid)
                    if exited and tid not in total_exit:
                        total_exit.append(tid)

            for x1, y1, x2, y2, tid in tracks:
                x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                roi_bgr = frame_bgr[y1:y2, x1:x2]
                if roi_bgr.size == 0:
                    continue

                emotion_label = None
                action_label = None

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
                        if face_info.get('emotion'):
                            emotion_label = face_info['emotion'].label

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
                        action_label = action

                if track_buffer:
                    track_buffer.add(tid, frame_idx, emotion=emotion_label, action=action_label)

                draw_person_info(frame_bgr, (x1, y1, x2-x1, y2-y1), int(tid))

        else:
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

        # ----- Behavior evaluation at interval -----
        if track_buffer and frame_idx % config.BEHAVIOR_INTERVAL == 0:
            for tid in track_buffer.all_tracks():
                buf = track_buffer.get(tid)
                if buf and len(buf) > 0:
                    behaviors = rule_engine.evaluate(buf)
                    for beh in behaviors:
                        # For webcam, we don't have a video_id; we could still log incidents to console.
                        incident_detector.update([beh], frame_idx, video_id=None, db=None)

        # ----- Draw zone and counters if counting is enabled -----
        if use_counting:
            overlay = frame_bgr.copy()
            cv2.rectangle(overlay,
                         (config.ZONE_X1, config.ZONE_Y1),
                         (config.ZONE_X2, config.ZONE_Y2),
                         config.ZONE_COLOR, -1)
            cv2.addWeighted(overlay, 0.3, frame_bgr, 0.7, 0, frame_bgr)
            cv2.rectangle(frame_bgr,
                         (config.ZONE_X1, config.ZONE_Y1),
                         (config.ZONE_X2, config.ZONE_Y2),
                         config.ZONE_COLOR, 2)
            cv2.putText(frame_bgr, f"Enter: {len(total_enter)}",
                        config.COUNTER_POSITION_ENTER,
                        getattr(cv2, config.COUNTER_FONT),
                        config.COUNTER_SCALE,
                        config.ENTER_COUNTER_COLOR,
                        config.COUNTER_THICKNESS)
            cv2.putText(frame_bgr, f"Exit: {len(total_exit)}",
                        config.COUNTER_POSITION_EXIT,
                        getattr(cv2, config.COUNTER_FONT),
                        config.COUNTER_SCALE,
                        config.EXIT_COUNTER_COLOR,
                        config.COUNTER_THICKNESS)

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)

        time.sleep(1.0 / config.WEBCAM_FPS_LIMIT)

    cap.release()
    logger.info("Webcam stopped.")

# ------------------------------------------------------------------
# Streamlit UI
# ------------------------------------------------------------------
def main():
    if "results" not in st.session_state:
        st.session_state.results = None
    if "processing" not in st.session_state:
        st.session_state.processing = False
    if "processed_filename" not in st.session_state:
        st.session_state.processed_filename = None

    st.markdown('<h1 class="main-header">👥 Jail Reporter AI Platform</h1>', unsafe_allow_html=True)

    st.sidebar.header("⚙️ Configuration")
    input_source = st.sidebar.radio("Input Source", ["Upload Video", "Live Camera"])

    mode = st.sidebar.selectbox(
        "Select Mode",
        [MODE_PEOPLE, MODE_FACE, MODE_ACTION, MODE_ALL],
        help="Choose processing pipeline"
    )

    use_counting = mode in [MODE_PEOPLE, MODE_ALL]
    use_face = mode in [MODE_FACE, MODE_ALL]
    use_action = mode in [MODE_ACTION, MODE_ALL]

    st.sidebar.subheader("Model Settings")
    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold",
        0.1, 1.0, config.CONFIDENCE_THRESHOLD, 0.1,
        help="Minimum confidence for person detection"
    )

    if use_counting:
        st.sidebar.subheader("Tracking Settings")
        max_age = st.sidebar.slider("Max Age", 5, 50, config.MAX_AGE)
        min_hits = st.sidebar.slider("Min Hits", 1, 10, config.MIN_HITS)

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

    # Behavior checkbox
    use_behavior = st.sidebar.checkbox("Enable Behavior Analysis", value=config.BEHAVIOR_ENABLED)

    if use_counting:
        st.sidebar.subheader("Counting Zone Settings")
        col1, col2 = st.sidebar.columns(2)
        with col1:
            zone_x1 = st.number_input("Zone Left (X1)", value=config.ZONE_X1)
            zone_y1 = st.number_input("Zone Top (Y1)", value=config.ZONE_Y1)
        with col2:
            zone_x2 = st.number_input("Zone Right (X2)", value=config.ZONE_X2)
            zone_y2 = st.number_input("Zone Bottom (Y2)", value=config.ZONE_Y2)

    col1, col2 = st.columns([2, 1])
    with col1:
        if input_source == "Upload Video":
            st.header("📹 Video Upload")
            uploaded_file = st.file_uploader("Choose a video file", type=['mp4', 'avi', 'mov', 'mkv'])

            if uploaded_file is not None:
                if st.button("🚀 Process Video"):
                    st.session_state.processing = True

                    config.CONFIDENCE_THRESHOLD = confidence_threshold
                    if use_counting:
                        config.MAX_AGE = max_age
                        config.MIN_HITS = min_hits
                        config.ZONE_X1 = int(zone_x1)
                        config.ZONE_Y1 = int(zone_y1)
                        config.ZONE_X2 = int(zone_x2)
                        config.ZONE_Y2 = int(zone_y2)

                    with st.spinner("Processing video..."):
                        results, message = process_video(uploaded_file, mode, use_behavior)

                    st.session_state.processing = False
                    st.session_state.results = results
                    if results:
                        st.session_state.processed_filename = uploaded_file.name
                        st.success(message)
                    else:
                        st.error(message)
        else:
            st.header("📸 Live Webcam Feed")
            st.write("Press the button to start live processing with the selected mode.")
            st.session_state.processed_filename = None
            if st.button("▶️ Start Live Feed"):
                try:
                    process_webcam(mode, use_behavior)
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
                    st.metric("People Entered", results.get('enter_count', 0))
                    st.metric("People Exited", results.get('exit_count', 0))
                if use_face:
                    st.metric("Faces Detected", results.get('face_count', 0))
                if use_action:
                    st.metric("Actions Detected", results.get('action_count', 0))

            if (st.session_state.processed_filename and 
                os.path.exists(results['output_path'])):
                with open(results['output_path'], 'rb') as video_file:
                    st.download_button(
                        "📥 Download Processed Video",
                        data=video_file.read(),
                        file_name=f"processed_{st.session_state.processed_filename}",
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