"""
Utility functions for people counting and tracking.
"""

import cv2
import numpy as np


def corner_rect(img, bbox, l=30, rt=5, color_r=(255, 0, 255), t=2, padding=10):
    """
    Draw a corner rectangle around a bounding box.
    
    Args:
        img: Input image
        bbox: Bounding box (x, y, w, h)
        l: Length of corner lines
        rt: Thickness of corner lines
        color_r: Color of the rectangle (BGR)
        t: Thickness of lines
        padding: Padding around the bounding box
    """
    x, y, w, h = bbox

    # Add padding
    x -= padding
    y -= padding
    w += padding * 2
    h += padding * 2

    # Ensure the rectangle doesn't go out of the image bounds
    x = max(0, x)
    y = max(0, y)
    w = min(img.shape[1] - x, w)
    h = min(img.shape[0] - y, h)

    # Draw corners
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
    
    Args:
        img: Input image
        text: Text to display
        pos: Position (x, y) of the text
        font: Font type
        scale: Font scale
        thickness: Font thickness
        color_t: Text color (BGR)
        color_r: Rectangle background color (BGR)
    """
    # Get text size
    text_size = cv2.getTextSize(text, font, scale, thickness)[0]
    text_x, text_y = pos
    text_w, text_h = text_size[0], text_size[1]

    # Draw rectangle
    cv2.rectangle(img, (text_x, text_y - text_h - 5), (text_x + text_w + 5, text_y + 5), color_r, -1)

    # Put text
    cv2.putText(img, text, (text_x, text_y), font, scale, color_t, thickness)


def get_coco_class_names():
    """
    Get COCO dataset class names.
    
    Returns:
        List of class names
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
    
    Args:
        output_path: Path to output video file
        frame_width: Width of video frames
        frame_height: Height of video frames
        fps: Frames per second
        
    Returns:
        VideoWriter object
    """
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    return cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
