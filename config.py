"""
Configuration file for people counting and tracking parameters.
"""
import cv2 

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
# LIMITS_UP = [103, 161, 296, 161]
# LIMITS_DOWN = [527, 489, 735, 489]

# Line detection tolerance (pixels)
# LINE_TOLERANCE = 15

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

# # Counter display configuration
# COUNTER_FONT = "FONT_HERSHEY_PLAIN"
# COUNTER_SCALE = 2
# COUNTER_THICKNESS = 2
# UP_COUNTER_COLOR = (0, 255, 0)  # Green
# DOWN_COUNTER_COLOR = (0, 0, 255)  # Red
# COUNTER_POSITION_UP = (50, 50)
# COUNTER_POSITION_DOWN = (50, 100)

# Zone configuration (entry/exit counting zone)
ZONE_X1 = 250
ZONE_Y1 = 200
ZONE_X2 = 1000
ZONE_Y2 = 800

# Display colors for zone and counters
ZONE_COLOR = (0, 255, 255)      # Yellow (BGR)
ENTER_COUNTER_COLOR = (0, 255, 0)   # Green
EXIT_COUNTER_COLOR = (0, 0, 255)    # Red
COUNTER_POSITION_ENTER = (50, 50)    # Top-left for enter count
COUNTER_POSITION_EXIT = (50, 100)    # For exit count
COUNTER_FONT = "FONT_HERSHEY_PLAIN"
COUNTER_SCALE = 2
COUNTER_THICKNESS = 2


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
DEVICE = "cuda"


# Webcam / Live streaming
CAMERA_INDEX = 0                 # default camera
WEBCAM_FPS_LIMIT = 15            # max frames per second to process (to reduce load)



# Behavior analysis settings
BEHAVIOR_ENABLED = False                     # Master switch
BEHAVIOR_INTERVAL = 20                       # Frames between behavior evaluations
BEHAVIOR_BUFFER_SIZE = 60                     # Frames to keep per track
BEHAVIOR_RULES_PATH = "rules.yaml"            # Path to rule definitions
BEHAVIOR_CONFIDENCE_THRESHOLD = 0.5            # Min confidence for emotion/action to be considered

# Database
DATABASE_PATH = "jail_reporter.db"