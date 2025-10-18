# People Counter and Tracker

This project converts a Jupyter notebook for people counting and tracking into organized Python scripts.

## Files Overview

- `streamlit_app.py` - **Streamlit GUI application** (recommended)
- `run_app.py` - Simple script to launch the Streamlit app
- `people_counter.py` - Command-line script with line-based counting functionality
- `people_tracker.py` - Command-line script for tracking people without counting
- `utils.py` - Utility functions for drawing and video processing
- `config.py` - Configuration file for easy parameter adjustment
- `requirements.txt` - Python dependencies
- `People_Counter.ipynb` - Original Jupyter notebook

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Download the YOLO model (will be downloaded automatically on first run):
   - The script will download `yolov8l.pt` automatically

## Usage

### 🌟 Streamlit GUI App (Recommended)

**Easy way to run the app:**
```bash
python run_app.py
```

**Or manually:**
```bash
streamlit run streamlit_app.py
```

**Features:**
- 📹 **Video Upload**: Drag & drop video files
- ⚙️ **Real-time Configuration**: Adjust parameters in the sidebar
- 🎯 **Two Modes**: People Counter (with counting lines) or People Tracker (tracking only)
- 📊 **Live Results**: See processing progress and results
- 🎬 **Preview Frames**: View sample processed frames
- 📥 **Download**: Get the processed video with annotations
- 🎨 **Modern UI**: Clean, responsive interface

### Command Line Scripts

**People Counter (with counting lines):**
```bash
python people_counter.py
```

**People Tracker (simplified):**
```bash
python people_tracker.py
```

Both scripts:
- Detect and track people in a video
- Draw bounding boxes and IDs
- Save the processed video with annotations
- The counter version includes line-based counting functionality

## Configuration

Edit `config.py` to adjust:
- Input/output video paths
- Model parameters
- Tracking parameters
- Counting line coordinates
- Display settings

## Key Features

- **YOLO Detection**: Uses YOLOv8 for person detection
- **SORT Tracking**: Implements SORT algorithm for object tracking
- **Line-based Counting**: Counts people crossing predefined lines
- **Visual Annotations**: Draws bounding boxes, IDs, and counting lines
- **Configurable**: Easy parameter adjustment through config file
- **Modular Design**: Separated utilities and configuration

## Video Requirements

- Input video should be in MP4 format
- The script expects the video file to be named `people.mp4` by default
- You can change the input video path in `config.py`

## Output

- Processed video with annotations saved as `output_people.mp4`
- Console output showing processing progress and final counts