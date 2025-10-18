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

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'processing' not in st.session_state:
    st.session_state.processing = False
if 'results' not in st.session_state:
    st.session_state.results = None

@st.cache_resource
def load_model():
    """Load YOLO model with caching."""
    try:
        model = YOLO(config.MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

def process_video(uploaded_file, use_counting=True, custom_config=None):
    """Process uploaded video with people detection and tracking."""
    
    # Create temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name
    
    try:
        # Load model
        if st.session_state.model is None:
            st.session_state.model = load_model()
        
        if st.session_state.model is None:
            return None, "Failed to load model"
        
        # Get class names
        class_names = get_coco_class_names()
        
        # Initialize tracker
        tracker = Sort(max_age=config.MAX_AGE, min_hits=config.MIN_HITS, iou_threshold=config.IOU_THRESHOLD)
        
        # Setup video capture
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return None, "Could not open video file"
        
        # Get video properties
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Create output file
        output_path = "output_processed.mp4"
        out = setup_video_writer(output_path, frame_width, frame_height, fps)
        
        # Initialize counting lists
        total_count_up = []
        total_count_down = []
        
        # Progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        frame_count = 0
        processed_frames = []
        
        while cap.isOpened():
            success, img = cap.read()
            if not success:
                break
            
            frame_count += 1
            
            # Update progress
            progress = frame_count / total_frames
            progress_bar.progress(progress)
            status_text.text(f"Processing frame {frame_count}/{total_frames}")
            
            # Run YOLO detection
            results = st.session_state.model(img, stream=True)
            detections = np.empty((0, 5))
            
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    # Bounding Box
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    w, h = x2 - x1, y2 - y1
                    
                    # Confidence
                    conf = math.ceil((box.conf[0] * 100)) / 100
                    # Class Name
                    cls = int(box.cls[0])
                    current_class = class_names[cls]
                    
                    if current_class == config.TARGET_CLASS and conf > config.CONFIDENCE_THRESHOLD:
                        current_array = np.array([x1, y1, x2, y2, conf])
                        detections = np.vstack((detections, current_array))
            
            # Update tracker
            results_tracker = tracker.update(detections)
            
            # Draw counting lines if counting is enabled
            if use_counting:
                cv2.line(img, (config.LIMITS_UP[0], config.LIMITS_UP[1]), 
                        (config.LIMITS_UP[2], config.LIMITS_UP[3]), (0, 0, 255), 5)
                cv2.line(img, (config.LIMITS_DOWN[0], config.LIMITS_DOWN[1]), 
                        (config.LIMITS_DOWN[2], config.LIMITS_DOWN[3]), (0, 0, 255), 5)
            
            # Process tracked objects
            for result in results_tracker:
                x1, y1, x2, y2, id = result
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                w, h = x2 - x1, y2 - y1
                
                # Draw bounding box and ID label
                corner_rect(img, (x1, y1, w, h), l=config.CORNER_LENGTH, rt=config.CORNER_THICKNESS, 
                           color_r=config.CORNER_COLOR, padding=config.BOUNDING_BOX_PADDING)
                put_text_rect(img, f'ID: {int(id)}', (max(0, x1), max(35, y1)),
                             scale=config.TEXT_SCALE, thickness=config.TEXT_THICKNESS, 
                             color_t=config.TEXT_COLOR, color_r=config.TEXT_BACKGROUND_COLOR)
                
                # Calculate center point
                cx, cy = x1 + w // 2, y1 + h // 2
                cv2.circle(img, (cx, cy), 5, config.CORNER_COLOR, cv2.FILLED)
                
                # Counting logic (if enabled)
                if use_counting:
                    # Check for crossing the upper line
                    if (config.LIMITS_UP[0] < cx < config.LIMITS_UP[2] and 
                        config.LIMITS_UP[1] - config.LINE_TOLERANCE < cy < config.LIMITS_UP[1] + config.LINE_TOLERANCE):
                        if total_count_up.count(id) == 0:
                            total_count_up.append(id)
                            cv2.line(img, (config.LIMITS_UP[0], config.LIMITS_UP[1]), 
                                    (config.LIMITS_UP[2], config.LIMITS_UP[3]), (0, 255, 0), 5)
                    
                    # Check for crossing the lower line
                    if (config.LIMITS_DOWN[0] < cx < config.LIMITS_DOWN[2] and 
                        config.LIMITS_DOWN[1] - config.LINE_TOLERANCE < cy < config.LIMITS_DOWN[1] + config.LINE_TOLERANCE):
                        if total_count_down.count(id) == 0:
                            total_count_down.append(id)
                            cv2.line(img, (config.LIMITS_DOWN[0], config.LIMITS_DOWN[1]), 
                                    (config.LIMITS_DOWN[2], config.LIMITS_DOWN[3]), (0, 255, 0), 5)
            
            # Display counters if counting is enabled
            if use_counting:
                cv2.putText(img, str(len(total_count_up)), config.COUNTER_POSITION_UP, 
                           getattr(cv2, config.COUNTER_FONT), config.COUNTER_SCALE, 
                           config.UP_COUNTER_COLOR, config.COUNTER_THICKNESS)
                cv2.putText(img, str(len(total_count_down)), config.COUNTER_POSITION_DOWN, 
                           getattr(cv2, config.COUNTER_FONT), config.COUNTER_SCALE, 
                           config.DOWN_COUNTER_COLOR, config.COUNTER_THICKNESS)
            
            # Write frame to output video
            out.write(img)
            
            # Store some frames for preview (every 30th frame)
            if frame_count % 30 == 0:
                processed_frames.append(img.copy())
        
        # Release resources
        cap.release()
        out.release()
        
        # Clean up temporary file
        os.unlink(tmp_path)
        
        # Prepare results
        results = {
            'output_path': output_path,
            'total_frames': total_frames,
            'count_up': len(total_count_up),
            'count_down': len(total_count_down),
            'preview_frames': processed_frames[:5]  # First 5 preview frames
        }
        
        return results, "Processing completed successfully!"
        
    except Exception as e:
        # Clean up temporary file
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        return None, f"Error processing video: {str(e)}"

def main():
    """Main Streamlit app."""
    
    # Header
    st.markdown('<h1 class="main-header">👥 People Counter & Tracker</h1>', unsafe_allow_html=True)
    
    # Sidebar for configuration
    st.sidebar.header("⚙️ Configuration")
    
    # Mode selection
    mode = st.sidebar.selectbox(
        "Select Mode",
        ["People Counter (with counting lines)", "People Tracker (tracking only)"],
        help="Choose between counting people crossing lines or just tracking them"
    )
    
    use_counting = mode == "People Counter (with counting lines)"
    
    # Model settings
    st.sidebar.subheader("Model Settings")
    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.1,
        max_value=1.0,
        value=config.CONFIDENCE_THRESHOLD,
        step=0.1,
        help="Minimum confidence for person detection"
    )
    
    # Tracking settings
    st.sidebar.subheader("Tracking Settings")
    max_age = st.sidebar.slider(
        "Max Age",
        min_value=5,
        max_value=50,
        value=config.MAX_AGE,
        help="Maximum frames to keep a track without detection"
    )
    
    min_hits = st.sidebar.slider(
        "Min Hits",
        min_value=1,
        max_value=10,
        value=config.MIN_HITS,
        help="Minimum detections before a track is confirmed"
    )
    
    # Counting line settings (only show if counting mode is selected)
    if use_counting:
        st.sidebar.subheader("Counting Line Settings")
        st.sidebar.info("Adjust counting line coordinates. Format: [x1, y1, x2, y2]")
        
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
        
        line_tolerance = st.sidebar.slider(
            "Line Tolerance",
            min_value=5,
            max_value=50,
            value=config.LINE_TOLERANCE,
            help="Tolerance in pixels for line crossing detection"
        )
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📹 Video Upload")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose a video file",
            type=['mp4', 'avi', 'mov', 'mkv'],
            help="Upload a video file to process"
        )
        
        if uploaded_file is not None:
            # Display video info
            st.success(f"✅ File uploaded: {uploaded_file.name}")
            st.info(f"📊 File size: {uploaded_file.size / (1024*1024):.2f} MB")
            
            # Process button
            if st.button("🚀 Process Video", type="primary"):
                st.session_state.processing = True
                
                # Update config with sidebar values
                config.CONFIDENCE_THRESHOLD = confidence_threshold
                config.MAX_AGE = max_age
                config.MIN_HITS = min_hits
                
                if use_counting:
                    config.LIMITS_UP = [int(up_x1), int(up_y1), int(up_x2), int(up_y2)]
                    config.LIMITS_DOWN = [int(down_x1), int(down_y1), int(down_x2), int(down_y2)]
                    config.LINE_TOLERANCE = line_tolerance
                
                # Process video
                with st.spinner("Processing video... This may take a while."):
                    results, message = process_video(uploaded_file, use_counting)
                
                st.session_state.processing = False
                st.session_state.results = results
                
                if results:
                    st.success(message)
                else:
                    st.error(message)
    
    with col2:
        st.header("📊 Results")
        
        if st.session_state.results:
            results = st.session_state.results
            
            # Display metrics
            col_metric1, col_metric2 = st.columns(2)
            
            with col_metric1:
                st.metric("Total Frames", results['total_frames'])
            
            with col_metric2:
                if use_counting:
                    st.metric("People Counted Up", results['count_up'])
                    st.metric("People Counted Down", results['count_down'])
                else:
                    st.metric("People Tracked", "N/A")
            
            # Download processed video
            if os.path.exists(results['output_path']):
                with open(results['output_path'], 'rb') as video_file:
                    st.download_button(
                        label="📥 Download Processed Video",
                        data=video_file.read(),
                        file_name=f"processed_{uploaded_file.name}",
                        mime="video/mp4"
                    )
            
            # Preview frames
            if results['preview_frames']:
                st.subheader("🎬 Preview Frames")
                for i, frame in enumerate(results['preview_frames']):
                    st.image(frame, caption=f"Frame {i*30}", use_column_width=True)
        else:
            st.info("👆 Upload and process a video to see results here")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666;'>
            <p>Built with Streamlit | Powered by YOLO & SORT</p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
