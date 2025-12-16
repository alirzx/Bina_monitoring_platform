from deepface_Face_detection import FaceDetectionModule
import json

# -------------------- Configuration -------------------- #
known_faces_folder = r"D:\hami_system_sharif\Jail_reporter\samples"   # Folder containing known face images
image_path = r"D:\hami_system_sharif\Jail_reporter\test3.jpg"          # Input image path
# video_path = r"D:\hami_system_sharif\Jail_reporter\test_video.mp4"   # Optional: video file path
# webcam_index = 0                                                     # Optional: webcam index

camera_location = "Entrance"  # Logical location of the camera feed

# -------------------- Initialize Face Detection Module -------------------- #
face_detector = FaceDetectionModule(
    known_faces_folder=known_faces_folder,
    detection_model="cnn",       # 'hog' for CPU, 'cnn' if CUDA/GPU is available
    tolerance=0.6,
    camera_location=camera_location,
    analyze_emotion=True         # Enable emotion and age detection via DeepFace
)

# -------------------- Run Detection -------------------- #
# NOTE:
# `show` controls if the annotated image/video should be displayed in a window.
# Set it to False for backend processing or server runs.
results = face_detector.detect(
    input_source=image_path,
    resize_width=800,            # Resize for performance (optional)
    show=True                   # Do NOT open image window unless explicitly desired
)

# -------------------- Handle Results -------------------- #
if not results:
    print("No faces detected.")
else:
    # Pretty-print results in structured JSON
    print(json.dumps(results, indent=4, ensure_ascii=False))

    # Or show results per face in human-readable format
    print("\n--- Detection Summary ---")
    for idx, res in enumerate(results, 1):
        print(f"[{idx}] Name: {res['name']}")
        print(f"     Distance: {res['distance']}")
        print(f"     BBox: {res['bbox']}")
        print(f"     Emotion: {res.get('dominant_emotion', 'N/A')}")
        print(f"     Age: {res.get('age', 'N/A')}")
        print(f"     Timestamp: {res['timestamp']}")
        print(f"     Location: {res['location']}")
        print("-" * 50)

# -------------------- Optional: Uncomment for other sources -------------------- #
# results_video = face_detector.detect(
#     input_source=video_path,
#     resize_width=640,
#     show=True
# )

# results_webcam = face_detector.detect(
#     input_source=webcam_index,
#     resize_width=640,
#     show=True
# )
