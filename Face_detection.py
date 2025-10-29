import cv2
import face_recognition
import os
import numpy as np
from datetime import datetime
from typing import List, Dict, Union
from deepface import DeepFace


# Input (image/video/webcam)
#         │
#         ▼
#  Preprocessing (resize + RGB)  <───> (Shared for FaceRecog + DeepFace)
#         │
#         ▼
# Face Detection (face_recognition)
#         │
#         ▼
# Face Embedding Extraction
#         │
#         ▼
# Face Comparison to Known Faces (_compare_face)
#         │
#         ▼
# Emotion Analysis per Face (_analyze_emotion)
#         │
#         ▼
# Frame Annotation (_annotate_frame)
#         │
#         ▼
# Store/Return JSON results
#         │
#         ▼
# Display Frame (optional)


class FaceDetectionModule:
    """
    Professional Face Detection and Recognition module with Emotion Detection.
    
    Features:
    - Load known faces from folder and compute embeddings.
    - Detect faces in image, video file, or webcam.
    - Recognize faces against stored embeddings.
    - Analyze emotion (and optionally age) using DeepFace.
    - Returns structured JSON results.
    - Annotates frames with bounding boxes, name, emotion, timestamp, and location.
    """

    

    def __init__(self, known_faces_folder: str = None, detection_model: str = "hog",
                 tolerance: float = 0.6, camera_location: str = "Unknown", analyze_emotion: bool = True):
        self.detection_model = detection_model
        self.tolerance = tolerance
        self.camera_location = camera_location
        self.analyze_emotion_flag = analyze_emotion

        self.known_encodings: List[np.ndarray] = []
        self.known_names: List[str] = []

        if known_faces_folder:
            self.load_known_faces(known_faces_folder)

    # -------------------- Preprocessing -------------------- #
    def load_known_faces(self, folder_path: str):
        """Load images from folder and compute embeddings."""
        encodings = []
        names = []

        for file_name in os.listdir(folder_path):
            file_path = os.path.join(folder_path, file_name)
            if file_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                try:
                    img = cv2.imread(file_path)
                    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    face_encs = face_recognition.face_encodings(rgb_img)
                    if face_encs:
                        encodings.append(face_encs[0])
                        names.append(os.path.splitext(file_name)[0])
                except Exception as e:
                    print(f"[Warning] Failed to encode {file_name}: {e}")

        self.known_encodings = encodings
        self.known_names = names

    def _preprocess_frame(self, frame: np.ndarray, resize_width: int = None) -> np.ndarray:
        """Resize and convert frame to RGB for face_recognition and DeepFace."""
        if resize_width:
            ratio = resize_width / frame.shape[1]
            frame = cv2.resize(frame, (resize_width, int(frame.shape[0] * ratio)))
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return rgb_frame

    # -------------------- Face Recognition -------------------- #
    def _compare_face(self, encoding: np.ndarray) -> Dict[str, Union[str, float]]:
        """Compare a face encoding to known faces and return name and distance."""
        if not self.known_encodings:
            return {"name": "Unknown", "distance": None}

        distances = face_recognition.face_distance(self.known_encodings, encoding)
        best_idx = np.argmin(distances)
        if distances[best_idx] <= self.tolerance:
            return {"name": self.known_names[best_idx], "distance": float(distances[best_idx])}
        else:
            return {"name": "Unknown", "distance": float(distances[best_idx])}

    # -------------------- Emotion Detection -------------------- #
    def _analyze_emotion(self, frame: np.ndarray, bbox: tuple) -> Dict[str, Union[str, float]]:
        """Analyze emotion using DeepFace for the given bounding box."""
        x, y, w, h = bbox
        face_img = frame[y:y+h, x:x+w]
        if face_img.size == 0:
            return {"dominant_emotion": None, "age": None}

        try:
            result = DeepFace.analyze(face_img, actions=['emotion', 'age'], enforce_detection=False)
            if isinstance(result, list):
                face_result = result[0]
            else:
                face_result = result
            return {
                "dominant_emotion": face_result.get("dominant_emotion"),
                "age": face_result.get("age")
            }
        except Exception as e:
            print(f"[Warning] Emotion analysis failed: {e}")
            return {"dominant_emotion": None, "age": None}

    # -------------------- Annotation -------------------- #
    def _annotate_frame(self, frame: np.ndarray, bbox: tuple, name: str, emotion_data: dict, timestamp: str) -> np.ndarray:
        """Draw bounding box, name, emotion, timestamp, and location on the frame."""
        top, right, bottom, left = bbox
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

        # Labels
        labels = [f"Name: {name}"]
        if self.analyze_emotion_flag and emotion_data:
            labels.append(f"Emotion: {emotion_data.get('dominant_emotion', 'N/A')}")
            if 'age' in emotion_data:
                labels.append(f"Age: {emotion_data.get('age', 'N/A')}")
        labels.append(f"Detected at: {timestamp}")
        labels.append(f"Location: {self.camera_location}")

        # Write labels
        y_label = top - 10 if top - 10 > 10 else bottom + 20
        for i, line in enumerate(labels):
            cv2.putText(frame, line, (left, y_label + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return frame

    # -------------------- Main Detection -------------------- #
    def detect(self, input_source: Union[str, int], resize_width: int = None,
               show: bool = True, max_frames: int = None) -> List[Dict]:
        """
        Main method to detect faces, recognize them, and optionally analyze emotion.
        Returns a list of JSON-like dictionaries per detected face.
        """
        results = []

        # Determine input type: video/webcam or image
        if isinstance(input_source, int) or (isinstance(input_source, str) and input_source.lower().endswith(('.mp4', '.avi', '.mov'))):
            cap = cv2.VideoCapture(input_source)
            frame_count = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret or (max_frames and frame_count >= max_frames):
                    break

                rgb_frame = self._preprocess_frame(frame, resize_width)
                face_locations = face_recognition.face_locations(rgb_frame, model=self.detection_model)
                face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                for encoding, bbox in zip(face_encodings, face_locations):
                    face_info = self._compare_face(encoding)
                    emotion_info = self._analyze_emotion(rgb_frame, bbox) if self.analyze_emotion_flag else {}
                    result_entry = {
                        "bbox": bbox,
                        "name": face_info["name"],
                        "distance": face_info["distance"],
                        "dominant_emotion": emotion_info.get("dominant_emotion"),
                        "age": emotion_info.get("age"),
                        "timestamp": timestamp,
                        "location": self.camera_location
                    }
                    results.append(result_entry)
                    frame = self._annotate_frame(frame, bbox, face_info["name"], emotion_info, timestamp)

                if show:
                    cv2.imshow("Face & Emotion Detection", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

                frame_count += 1

            cap.release()
            cv2.destroyAllWindows()

        else:
            # Single image
            frame = cv2.imread(input_source)
            if frame is None:
                raise FileNotFoundError(f"Could not load image: {input_source}")

            rgb_frame = self._preprocess_frame(frame, resize_width)
            face_locations = face_recognition.face_locations(rgb_frame, model=self.detection_model)
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            for encoding, bbox in zip(face_encodings, face_locations):
                face_info = self._compare_face(encoding)
                emotion_info = self._analyze_emotion(rgb_frame, bbox) if self.analyze_emotion_flag else {}
                result_entry = {
                    "bbox": bbox,
                    "name": face_info["name"],
                    "distance": face_info["distance"],
                    "dominant_emotion": emotion_info.get("dominant_emotion"),
                    "age": emotion_info.get("age"),
                    "timestamp": timestamp,
                    "location": self.camera_location
                }
                results.append(result_entry)
                frame = self._annotate_frame(frame, bbox, face_info["name"], emotion_info, timestamp)

            if show:
                cv2.imshow("Face & Emotion Detection", frame)
                cv2.waitKey(0)
                cv2.destroyAllWindows()

        return results


