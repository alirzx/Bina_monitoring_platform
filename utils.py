"""
Utility functions for people counting and tracking.
Includes professional drawing routines with consistent color palette.
"""

import cv2
import numpy as np

# Color palette (BGR format)
COLOR_PERSON = (255, 191, 0)       # amber
COLOR_FACE = (255, 0, 0)           # blue
COLOR_ACTION = (0, 255, 0)         # green
COLOR_TEXT_BG = (0, 0, 0)          # black
COLOR_TEXT_FG = (255, 255, 255)    # white
COLOR_CORNER = (255, 0, 255)       # magenta (original)
COLOR_UP_LINE = (0, 255, 0)        # green when crossed
COLOR_DOWN_LINE = (0, 0, 255)      # red when crossed
COLOR_LINE_DEFAULT = (0, 0, 255)   # red

def corner_rect(img, bbox, l=30, rt=5, color_r=COLOR_CORNER, t=2, padding=10):
    """
    Draw a corner rectangle around a bounding box.
    """
    x, y, w, h = bbox
    x -= padding
    y -= padding
    w += padding * 2
    h += padding * 2
    x = max(0, x)
    y = max(0, y)
    w = min(img.shape[1] - x, w)
    h = min(img.shape[0] - y, h)

    cv2.line(img, (x, y), (x + l, y), color_r, t)
    cv2.line(img, (x, y), (x, y + l), color_r, t)
    cv2.line(img, (x + w, y), (x + w - l, y), color_r, t)
    cv2.line(img, (x + w, y), (x + w, y + l), color_r, t)
    cv2.line(img, (x, y + h), (x, y + h - l), color_r, t)
    cv2.line(img, (x, y + h), (x + l, y + h), color_r, t)
    cv2.line(img, (x + w, y + h), (x + w, y + h - l), color_r, t)
    cv2.line(img, (x + w, y + h), (x + w - l, y + h), color_r, t)


def put_text_rect(img, text, pos, font=cv2.FONT_HERSHEY_SIMPLEX, scale=1,
                  thickness=2, color_t=COLOR_TEXT_FG, color_r=COLOR_TEXT_BG):
    """
    Draw text with a background rectangle.
    """
    text_size = cv2.getTextSize(text, font, scale, thickness)[0]
    text_x, text_y = pos
    text_w, text_h = text_size[0], text_size[1]
    cv2.rectangle(img, (text_x, text_y - text_h - 5), (text_x + text_w + 5, text_y + 5), color_r, -1)
    cv2.putText(img, text, (text_x, text_y), font, scale, color_t, thickness)


def draw_person_info(img, bbox, track_id):
    """
    Draw person bounding box (corner rectangle) and track ID.
    """
    x, y, w, h = bbox
    corner_rect(img, (x, y, w, h), color_r=COLOR_PERSON)
    put_text_rect(img, f"ID {track_id}", (x, y - 5), scale=0.7, thickness=2)


def draw_face_info(img, face_info, offset_x=0, offset_y=0):
    """
    Draw face bounding box and label.
    face_info: dict with keys 'bbox', 'name', 'emotion' (optional)
    offset_x, offset_y: offset for when drawing on parent ROI.
    """
    x1, y1, x2, y2 = face_info["bbox"]
    x1 += offset_x
    y1 += offset_y
    x2 += offset_x
    y2 += offset_y
    cv2.rectangle(img, (x1, y1), (x2, y2), COLOR_FACE, 2)
    label = face_info.get("name", "Unknown")
    emotion = face_info.get("emotion")
    if emotion:
        label += f" | {emotion.label} ({emotion.score*100:.1f}%)"
    cv2.putText(img, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_FACE, 1)


def draw_action_info(img, action, confidence, x1, y1, offset_y=-30):
    """
    Draw action label below the track ID.
    """
    text = f"{action} ({confidence:.2f})"
    cv2.putText(img, text, (x1, y1 + offset_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_ACTION, 1)


def get_coco_class_names():
    """Return COCO class names."""
    return ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
            "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
            "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
            "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
            "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
            "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
            "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
            "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
            "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
            "teddy bear", "hair drier", "toothbrush"]


def setup_video_writer(output_path, frame_width, frame_height, fps):
    """Create VideoWriter object."""
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    return cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))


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