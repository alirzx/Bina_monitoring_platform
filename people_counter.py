"""
People Counter Script with Line-based Counting
This script processes a video to detect and track people, counting them as they cross predefined lines.
"""

import cv2
import numpy as np
import math
from ultralytics import YOLO
from sort import Sort

from utils import corner_rect, put_text_rect, get_coco_class_names, setup_video_writer
import config


def main():
    """Main function to run people counting."""
    
    # Load YOLO model
    print(f"Loading YOLO model: {config.MODEL_PATH}")
    model = YOLO(config.MODEL_PATH)
    
    # Get class names
    class_names = get_coco_class_names()
    
    # Initialize tracker
    tracker = Sort(max_age=config.MAX_AGE, min_hits=config.MIN_HITS, iou_threshold=config.IOU_THRESHOLD)
    
    # Initialize counting lists
    total_count_up = []
    total_count_down = []
    
    # Setup video capture
    print(f"Opening video: {config.INPUT_VIDEO_PATH}")
    cap = cv2.VideoCapture(config.INPUT_VIDEO_PATH)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file {config.INPUT_VIDEO_PATH}")
        return
    
    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    print(f"Video properties: {frame_width}x{frame_height} @ {fps} FPS")
    
    # Setup video writer
    out = setup_video_writer(config.OUTPUT_VIDEO_PATH, frame_width, frame_height, fps)
    
    frame_count = 0
    
    print("Starting video processing...")
    
    while cap.isOpened():
        success, img = cap.read()
        if not success:
            break
        
        frame_count += 1
        if frame_count % 100 == 0:
            print(f"Processing frame {frame_count}")
        
        # Run YOLO detection
        results = model(img, stream=True)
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
        
        # Draw counting lines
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
        
        # Display counters
        cv2.putText(img, str(len(total_count_up)), config.COUNTER_POSITION_UP, 
                   getattr(cv2, config.COUNTER_FONT), config.COUNTER_SCALE, 
                   config.UP_COUNTER_COLOR, config.COUNTER_THICKNESS)
        cv2.putText(img, str(len(total_count_down)), config.COUNTER_POSITION_DOWN, 
                   getattr(cv2, config.COUNTER_FONT), config.COUNTER_SCALE, 
                   config.DOWN_COUNTER_COLOR, config.COUNTER_THICKNESS)
        
        # Write frame to output video
        out.write(img)
    
    # Release resources
    cap.release()
    out.release()
    
    print(f"Processing complete!")
    print(f"Total people counted going up: {len(total_count_up)}")
    print(f"Total people counted going down: {len(total_count_down)}")
    print(f"Output video saved as: {config.OUTPUT_VIDEO_PATH}")


if __name__ == "__main__":
    main()
