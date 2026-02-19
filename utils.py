"""
Utility functions for people counting and tracking, with drawing helpers for face and action info.
"""

import cv2
import numpy as np


def corner_rect(img, bbox, l=30, rt=5, color_r=(255, 0, 255), t=2, padding=10):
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
                  thickness=2, color_t=(255, 255, 255), color_r=(0, 0, 0)):
    """
    Draw text with a background rectangle.
    """
    text_size = cv2.getTextSize(text, font, scale, thickness)[0]
    text_x, text_y = pos
    text_w, text_h = text_size[0], text_size[1]

    cv2.rectangle(img, (text_x, text_y - text_h - 5), (text_x + text_w + 5, text_y + 5), color_r, -1)
    cv2.putText(img, text, (text_x, text_y), font, scale, color_t, thickness)


def draw_face_info(img, face_info, offset_x=0, offset_y=0):
    """
    Draw face bounding box and label on the image.
    face_info: dict with keys 'bbox', 'name', 'emotion' (optional)
    offset_x, offset_y: offset to apply to bbox (for when drawing on parent ROI)
    """
    x1, y1, x2, y2 = face_info["bbox"]
    x1 += offset_x
    y1 += offset_y
    x2 += offset_x
    y2 += offset_y
    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
    label = face_info.get("name", "Unknown")
    emotion = face_info.get("emotion")
    if emotion:
        label += f" | {emotion.label} ({emotion.score*100:.1f}%)"
    cv2.putText(img, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)


def draw_action_info(img, action, confidence, x1, y1, offset_y=-25):
    """
    Draw action label below the track ID.
    """
    text = f"{action} ({confidence:.2f})"
    cv2.putText(img, text, (x1, y1 + offset_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)


def get_coco_class_names():
    """
    Get COCO dataset class names.
    """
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
    """
    Setup video writer for output.
    """
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    return cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))