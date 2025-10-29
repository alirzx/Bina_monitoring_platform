from Face_detection import FaceDetectionModule  # Assuming the new class is saved as face_detection_module.py

# -------------------- Configuration -------------------- #
known_faces_folder = r"C:\Users\Lenovo\Downloads\images"  # Folder with known faces
image_path = r"C:\Users\Lenovo\Downloads\test_image.jpg"  # Image to process
# video_path = r"C:\Users\Lenovo\Downloads\test_video.mp4"  # Example video path
# webcam_index = 0  # Default webcam

camera_location = "Entrance"

# -------------------- Initialize the Module -------------------- #
face_detector = FaceDetectionModule(
    known_faces_folder=known_faces_folder,
    detection_model="hog",        # 'hog' for CPU, 'cnn' for GPU
    tolerance=0.6,
    camera_location=camera_location,
    analyze_emotion=True          # Enable emotion detection
)

# -------------------- Run Detection on Image -------------------- #
results = face_detector.detect(
    input_source=image_path,
    resize_width=800,             # Optional: resize for faster processing
    show=True                      # Display annotated frame
)

# -------------------- Print Results -------------------- #
for idx, res in enumerate(results):
    print(f"Detection {idx+1}:")
    print(f"  Name: {res['name']}")
    print(f"  Distance: {res['distance']}")
    print(f"  BBox: {res['bbox']}")
    print(f"  Dominant Emotion: {res.get('dominant_emotion', 'N/A')}")
    print(f"  Age: {res.get('age', 'N/A')}")
    print(f"  Timestamp: {res['timestamp']}")
    print(f"  Location: {res['location']}")
    print("-" * 50)

# -------------------- Uncomment to Run on Video -------------------- #
# results_video = face_detector.detect(
#     input_source=video_path,
#     resize_width=640,
#     show=True
# )

# -------------------- Uncomment to Run on Webcam -------------------- #
# results_webcam = face_detector.detect(
#     input_source=webcam_index,
#     resize_width=640,
#     show=True
# )
