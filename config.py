"""
Configuration file for people counting and tracking parameters.
"""

# Model configuration
MODEL_PATH = "yolov8l.pt"
CONFIDENCE_THRESHOLD = 0.3
TARGET_CLASS = "person"

# Tracking configuration
MAX_AGE = 20
MIN_HITS = 3
IOU_THRESHOLD = 0.3

# Counting lines configuration (format: [x1, y1, x2, y2])
# These coordinates define the counting lines in the video
LIMITS_UP = [103, 161, 296, 161]
LIMITS_DOWN = [527, 489, 735, 489]

# Line detection tolerance (pixels)
LINE_TOLERANCE = 15

# Video configuration
INPUT_VIDEO_PATH = "people.mp4"
OUTPUT_VIDEO_PATH = "output_people.mp4"

# Display configuration
CORNER_LENGTH = 9
CORNER_THICKNESS = 2
CORNER_COLOR = (255, 0, 255)  # BGR format
BOUNDING_BOX_PADDING = 15

# Text configuration
TEXT_SCALE = 1.2
TEXT_THICKNESS = 2
TEXT_COLOR = (255, 255, 255)  # White text
TEXT_BACKGROUND_COLOR = (0, 0, 0)  # Black background

# Counter display configuration
COUNTER_FONT = "FONT_HERSHEY_PLAIN"
COUNTER_SCALE = 2
COUNTER_THICKNESS = 2
UP_COUNTER_COLOR = (0, 255, 0)  # Green
DOWN_COUNTER_COLOR = (0, 0, 255)  # Red
COUNTER_POSITION_UP = (50, 50)
COUNTER_POSITION_DOWN = (50, 100)



#face_module
known_faces_folder = r"D:\hami_system_sharif\Jail_reporter\samples"
FACE_FRAME_INTERVAL = 2   # run face pipeline every N frames per track
FACE_CONFIDENCE_THRESHOLD = 0.5


# HAR (Human Action Recognition) settings
HAR_ENABLED = False                     # Master switch
HAR_MODEL_NAME = "prithivMLmods/Human-Action-Recognition"
HAR_INFERENCE_INTERVAL = 2               # Run every N frames per track
HAR_CONFIDENCE_THRESHOLD = 0.5
# Device is auto-detected in the module


#processor config
DEVICE:"auto"
import torch
def get_device(device_setting='auto'):
    """Return appropriate torch device string based on user setting."""
    if device_setting == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    elif device_setting == 'cuda':
        if torch.cuda.is_available():
            return 'cuda'
        else:
            print("Warning: CUDA requested but not available. Falling back to CPU.")
            return 'cpu'
    elif device_setting == 'cpu':
        return 'cpu'
    else:
        raise ValueError(f"Invalid device setting: {device_setting}")