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
        encodings, names = [], []

        if not os.path.isdir(folder_path):
            print(f"[Warning] Known faces folder not found: {folder_path}")
            self.known_encodings = encodings
            self.known_names = names
            return

        for file_name in sorted(os.listdir(folder_path)):
            if not file_name.lower().endswith((".png", ".jpg", ".jpeg")):
                continue

            img = cv2.imread(os.path.join(folder_path, file_name))
            if img is None:
                print(f"[Warning] Could not read image (skipping): {file_name}")
                continue

            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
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
    def _preprocess_frame(self, frame: np.ndarray, resize_width: Optional[int] = None):
        orig_h, orig_w = frame.shape[:2]
        scale_x = scale_y = 1.0

        if resize_width and frame.shape[1] != resize_width:
            ratio = resize_width / float(frame.shape[1])
            new_h = int(frame.shape[0] * ratio)
            frame = cv2.resize(frame, (resize_width, new_h))
            scale_x = orig_w / float(resize_width)
            scale_y = orig_h / float(new_h)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return rgb, scale_x, scale_y

    def _scale_face_location(self, face_location, scale_x, scale_y):
        top, right, bottom, left = face_location
        return (
            int(top * scale_y),
            int(right * scale_x),
            int(bottom * scale_y),
            int(left * scale_x),
        )

    # -------------------- Recognition -------------------- #
    def _compare_face(self, encoding):
        if not self.known_encodings:
            return {"name": "Unknown", "distance": None}

        distances = face_recognition.face_distance(self.known_encodings, encoding)
        idx = int(np.argmin(distances))
        d = float(distances[idx])

        return {
            "name": self.known_names[idx] if d <= self.tolerance else "Unknown",
            "distance": d,
        }

    # -------------------- Emotion -------------------- #
    def _analyze_emotion(self, rgb_frame, face_location):
        top, right, bottom, left = map(int, face_location)
        h, w = rgb_frame.shape[:2]

        top, left = max(0, top), max(0, left)
        bottom, right = min(h, bottom), min(w, right)

        if bottom <= top or right <= left:
            return {"dominant_emotion": None, "age": None}

        face_rgb = rgb_frame[top:bottom, left:right]
        face_bgr = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR)

        try:
            res = DeepFace.analyze(
                face_bgr,
                actions=["emotion", "age"],
                enforce_detection=False,
            )
            res = res[0] if isinstance(res, list) else res
            return {
                "dominant_emotion": res.get("dominant_emotion"),
                "age": int(res["age"]) if res.get("age") is not None else None,
            }
        except Exception as e:
            print(f"[Warning] DeepFace failed: {e}")
            return {"dominant_emotion": None, "age": None}

    # -------------------- Annotation -------------------- #
    def _annotate_frame(self, frame, face_location, name, emotion_info, timestamp):
        top, right, bottom, left = face_location
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

        labels = [f"Name: {name}"]
        if emotion_info:
            labels.append(f"Emotion: {emotion_info.get('dominant_emotion', 'N/A')}")
            labels.append(f"Age: {emotion_info.get('age', 'N/A')}")

        labels.append(f"Time: {timestamp}")
        labels.append(f"Location: {self.camera_location}")

        y = top - 10 if top > 20 else bottom + 20
        for i, t in enumerate(labels):
            cv2.putText(frame, t, (left, y + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
                
    def detect(self, input_source, resize_width=None, show=False):
        """
        Detect faces and recognize known people.
        
        input_source can be:
        - str → path to image file
        - np.ndarray → BGR image (full frame or ROI)
        """

        results = []

        # -------- LOAD IMAGE -------- #
        if isinstance(input_source, str):
            bgr = cv2.imread(input_source)
            if bgr is None:
                raise FileNotFoundError(input_source)

        elif isinstance(input_source, np.ndarray):
            bgr = input_source.copy()
        else:
            raise TypeError(f"Unsupported input type: {type(input_source)}")

        # -------- PREPROCESS -------- #
        rgb, sx, sy = self._preprocess_frame(bgr, resize_width)

        # -------- FACE DETECTION -------- #
        face_locations = face_recognition.face_locations(rgb, model=self.detection_model)
        encodings = face_recognition.face_encodings(rgb, face_locations)

        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        for enc, loc in zip(encodings, face_locations):
            loc_scaled = self._scale_face_location(loc, sx, sy)
            rec = self._compare_face(enc)
            emo = self._analyze_emotion(rgb, loc) if self.analyze_emotion_flag else {}

            results.append({
                "timestamp": ts,
                "bbox": list(loc_scaled),
                "name": rec["name"],
                "distance": rec["distance"],
                "dominant_emotion": emo.get("dominant_emotion"),
                "age": emo.get("age"),
                "location": self.camera_location,
            })

            if show:
                self._annotate_frame(bgr, loc_scaled, rec["name"], emo, ts)

        if show and isinstance(input_source, str):
            cv2.imshow("Face Detection", bgr)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return results
