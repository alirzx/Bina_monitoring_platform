import cv2
import face_recognition
import os
import numpy as np
from datetime import datetime
from typing import List, Dict, Union, Optional
from deepface import DeepFace


class FaceDetectionModule:
    """
    Face detection + recognition + emotion (DeepFace) module.

    - By default, detect(...) will NOT show GUI windows (show=False).
    - Returns standardized JSON-like results for every detected face.
    """

    def __init__(
        self,
        known_faces_folder: Optional[str] = None,
        detection_model: str = "hog",
        tolerance: float = 0.6,
        camera_location: str = "Unknown",
        analyze_emotion: bool = True,
    ):
        self.detection_model = detection_model
        self.tolerance = float(tolerance)
        self.camera_location = camera_location
        self.analyze_emotion_flag = bool(analyze_emotion)

        self.known_encodings: List[np.ndarray] = []
        self.known_names: List[str] = []

        if known_faces_folder:
            self.load_known_faces(known_faces_folder)

    # -------------------- Known faces loader -------------------- #
    def load_known_faces(self, folder_path: str) -> None:
        """Load known faces from a folder; skip unreadable images safely."""
        encodings: List[np.ndarray] = []
        names: List[str] = []

        if not os.path.isdir(folder_path):
            print(f"[Warning] Known faces folder not found: {folder_path}")
            self.known_encodings = encodings
            self.known_names = names
            return

        files = sorted(os.listdir(folder_path))
        for file_name in files:
            if not file_name.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            file_path = os.path.join(folder_path, file_name)
            img = cv2.imread(file_path)
            if img is None:
                print(f"[Warning] Could not read image (skipping): {file_path}")
                continue

            # Convert to RGB for face_recognition
            try:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            except Exception as e:
                print(f"[Warning] cvtColor failed for {file_name}: {e}")
                continue

            encs = face_recognition.face_encodings(rgb)
            if not encs:
                print(f"[Warning] No face found in known image (skipping): {file_name}")
                continue

            encodings.append(encs[0])
            names.append(os.path.splitext(file_name)[0])

        self.known_encodings = encodings
        self.known_names = names
        print(f"[Info] Loaded {len(encodings)} known face(s) from: {folder_path}")

    # -------------------- Preprocessing -------------------- #
    def _preprocess_frame(self, frame: np.ndarray, resize_width: Optional[int] = None) -> np.ndarray:
        """
        Resize (if requested) and convert BGR->RGB.
        Returns an RGB frame (numpy array).
        """
        if resize_width and frame.shape[1] != resize_width:
            ratio = resize_width / float(frame.shape[1])
            new_h = int(frame.shape[0] * ratio)
            frame = cv2.resize(frame, (resize_width, new_h))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return rgb

    # -------------------- Recognition -------------------- #
    def _compare_face(self, encoding: np.ndarray) -> Dict[str, Union[str, float, None]]:
        """
        Compare single face encoding against known encodings.
        Returns dict: {name, distance}
        """
        if not self.known_encodings:
            return {"name": "Unknown", "distance": None}

        distances = face_recognition.face_distance(self.known_encodings, encoding)
        if len(distances) == 0:
            return {"name": "Unknown", "distance": None}

        best_idx = int(np.argmin(distances))
        best_distance = float(distances[best_idx])
        if best_distance <= self.tolerance:
            return {"name": self.known_names[best_idx], "distance": best_distance}
        else:
            return {"name": "Unknown", "distance": best_distance}

    # -------------------- Emotion (DeepFace) -------------------- #
    def _analyze_emotion(self, rgb_frame: np.ndarray, face_location: tuple) -> Dict[str, Union[str, int, None]]:
        """
        Analyze emotion and age for the face specified by face_location.
        face_location is (top, right, bottom, left) — as returned by face_recognition.
        We'll crop from the rgb_frame, convert to BGR for DeepFace, and call analyze.
        """
        top, right, bottom, left = face_location
        # Validate coordinates
        h, w, _ = rgb_frame.shape
        top = max(0, int(top))
        right = min(w - 1, int(right))
        bottom = min(h - 1, int(bottom))
        left = max(0, int(left))

        if bottom <= top or right <= left:
            return {"dominant_emotion": None, "age": None}

        face_rgb = rgb_frame[top:bottom, left:right]
        if face_rgb.size == 0:
            return {"dominant_emotion": None, "age": None}

        # Convert to BGR for DeepFace to be safe (its internals use OpenCV conventions)
        face_bgr = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR)

        try:
            # enforce_detection=False to avoid raising when face is slightly off
            result = DeepFace.analyze(face_bgr, actions=["emotion", "age"], enforce_detection=False)
            if isinstance(result, list):
                face_res = result[0]
            else:
                face_res = result
            dominant = face_res.get("dominant_emotion", None)
            age = face_res.get("age", None)
            # Normalize types
            if isinstance(age, (float, np.floating)):
                age = int(round(age))
            if dominant is not None:
                dominant = str(dominant)
            return {"dominant_emotion": dominant, "age": age}
        except Exception as e:
            print(f"[Warning] DeepFace.analyze failed for face crop: {e}")
            return {"dominant_emotion": None, "age": None}

    # -------------------- Annotation -------------------- #
    def _annotate_frame(self, bgr_frame: np.ndarray, face_location: tuple, name: str, emotion_info: dict, timestamp: str) -> np.ndarray:
        """
        Draw bounding box and labels onto the BGR frame (in-place).
        face_location: (top, right, bottom, left)
        """
        top, right, bottom, left = face_location
        # Draw rectangle
        cv2.rectangle(bgr_frame, (left, top), (right, bottom), (0, 255, 0), 2)

        # Prepare labels
        labels = [f"Name: {name}"]
        if self.analyze_emotion_flag and emotion_info:
            dom = emotion_info.get("dominant_emotion", "N/A")
            labels.append(f"Emotion: {dom}")
            age = emotion_info.get("age", "N/A")
            labels.append(f"Age: {age}")
        labels.append(f"Time: {timestamp}")
        labels.append(f"Location: {self.camera_location}")

        # Write labels (stacked)
        y0 = top - 10 if top - 10 > 10 else bottom + 20
        for i, line in enumerate(labels):
            y = y0 + i * 18
            cv2.putText(bgr_frame, line, (left, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        return bgr_frame

    # -------------------- Main detect method -------------------- #
    def detect(
        self,
        input_source: Union[str, int],
        resize_width: Optional[int] = None,
        show: bool = False,
        max_frames: Optional[int] = None,
        frame_skip: int = 1,
    ) -> List[Dict]:
        """
        Detect faces + recognition + emotion.
        - input_source: image path OR video path OR webcam index (int).
        - resize_width: if provided, frames will be resized to this width for processing.
        - show: default False; if True, the annotated frames will be shown in a window.
        - max_frames: optional limit for video/webcam processing.
        - frame_skip: process every N-th frame (useful for heavy emotion models).
        Returns a list of detection dictionaries.
        """

        results: List[Dict] = []
        is_video = isinstance(input_source, int) or (isinstance(input_source, str) and input_source.lower().endswith((".mp4", ".avi", ".mov", ".mkv")))

        # Helper to build a single result record
        def _make_result(frame_idx: int, timestamp: str, face_location: tuple, name: str, distance, emotion_info: dict):
            return {
                "frame_index": frame_idx,
                "timestamp": timestamp,
                "bbox": [int(face_location[0]), int(face_location[1]), int(face_location[2]), int(face_location[3])],
                "name": name,
                "distance": (None if distance is None else float(distance)),
                "dominant_emotion": emotion_info.get("dominant_emotion") if emotion_info else None,
                "age": emotion_info.get("age") if emotion_info else None,
                "location": self.camera_location,
            }

        if is_video:
            cap = cv2.VideoCapture(input_source)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video source: {input_source}")

            frame_idx = 0
            processed_frames = 0
            while cap.isOpened():
                ret, bgr_frame = cap.read()
                if not ret:
                    break

                if max_frames and processed_frames >= max_frames:
                    break

                # Frame skipping
                if frame_idx % frame_skip != 0:
                    frame_idx += 1
                    continue

                rgb_frame = self._preprocess_frame(bgr_frame, resize_width)
                face_locations = face_recognition.face_locations(rgb_frame, model=self.detection_model)
                face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                for enc, loc in zip(face_encodings, face_locations):
                    recog = self._compare_face(enc)
                    name = recog.get("name", "Unknown")
                    distance = recog.get("distance", None)

                    emotion_info = {"dominant_emotion": None, "age": None}
                    if self.analyze_emotion_flag:
                        emotion_info = self._analyze_emotion(rgb_frame, loc)

                    # Append result JSON
                    res = _make_result(frame_idx, timestamp, loc, name, distance, emotion_info)
                    results.append(res)

                    # Annotate BGR frame if requested
                    if show:
                        self._annotate_frame(bgr_frame, loc, name, emotion_info, timestamp)

                if show:
                    cv2.imshow("Face & Emotion", bgr_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_idx += 1
                processed_frames += 1

            cap.release()
            if show:
                cv2.destroyAllWindows()

        else:
            # Single image path
            bgr_frame = cv2.imread(input_source)
            if bgr_frame is None:
                raise FileNotFoundError(f"Could not load image: {input_source}")

            rgb_frame = self._preprocess_frame(bgr_frame, resize_width)
            face_locations = face_recognition.face_locations(rgb_frame, model=self.detection_model)
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            for idx, (enc, loc) in enumerate(zip(face_encodings, face_locations)):
                recog = self._compare_face(enc)
                name = recog.get("name", "Unknown")
                distance = recog.get("distance", None)

                emotion_info = {"dominant_emotion": None, "age": None}
                if self.analyze_emotion_flag:
                    emotion_info = self._analyze_emotion(rgb_frame, loc)

                res = _make_result(0, timestamp, loc, name, distance, emotion_info)
                results.append(res)

                if show:
                    self._annotate_frame(bgr_frame, loc, name, emotion_info, timestamp)

            if show:
                cv2.imshow("Face & Emotion", bgr_frame)
                cv2.waitKey(0)
                cv2.destroyAllWindows()

        return results
