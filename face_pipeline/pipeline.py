import cv2
import numpy as np
import torch
from typing import Dict
from insightface.app import FaceAnalysis

from .face_config import FacePipelineConfig
from .models import FaceModels
from .alignment import align_face
#from .similarity import recognize_face
from .types import FaceResult, EmotionResult

from .recognition.database import load_face_database
from .recognition.matcher import match_face



class FacePipeline:
    """
    Face analysis pipeline:
      - Face detection & landmarks: InsightFace Buffalo-S
      - Face alignment: 5-point similarity transform
      - Face recognition: ArcFace (ONNX)
      - Optional: age / emotion (future-ready)
    """

    def __init__(self, config: FacePipelineConfig):
        self.config = config
        self.device = "cuda" if config.use_cuda and torch.cuda.is_available() else "cpu"

        # Load recognition & optional models
        self.models = FaceModels(config)

        # In-memory identity database (name -> embedding)
        self.known_embeddings: Dict[str, np.ndarray] = {}

        # InsightFace detector (handles detection + landmarks internally)
        ctx_id = 0 if self.device == "cuda" else -1
        self.detector = FaceAnalysis(name="buffalo_s")
        self.detector.prepare(ctx_id=ctx_id)

        print(f"[INFO] FacePipeline initialized | device={self.device}")

    # ======================================================
    # Identity management
    # ======================================================
    def add_known_face(self, name: str, embedding: np.ndarray):
        """Register a known identity embedding."""
        self.known_embeddings[name] = embedding

    
    def load_face_database(self, db_dir: str):
        """
        Load face database from disk.
        """
        self.known_embeddings = load_face_database(db_dir)


    # ======================================================
    # Detection
    # ======================================================
    def _detect_faces(self, image: np.ndarray):
        """
        Detect faces using InsightFace Buffalo-S.

        Returns:
            faces: list of InsightFace Face objects
        """
        return self.detector.get(image)

    # ======================================================
    # Recognition
    # ======================================================
    def _extract_embedding(self, aligned_face: np.ndarray) -> np.ndarray:
        """
        Extract ArcFace embedding.

        ArcFace expects:
            (img - 127.5) / 127.5
            RGB, 112x112
        """
        img = aligned_face.astype(np.float32)
        img = (img - 127.5) / 127.5

        img = np.transpose(img, (2, 0, 1))[None]  # BCHW
        input_name = self.models.arcface_session.get_inputs()[0].name

        embedding = self.models.arcface_session.run(
            None, {input_name: img}
        )[0]

        emb = embedding.flatten()
        emb = emb / np.linalg.norm(emb)
        return emb
        #return embedding.flatten()

    def _predict_emotion(self, aligned_face: np.ndarray):
        """
        Predict facial expression using ONNX FER model.
        Expected input: NCHW, grayscale, float32, [0,1]
        """
        if self.models.emotion_session is None:
            return None

        # Resize to FER size (most models use 48x48 or 96x96)
        img = cv2.resize(aligned_face, (48, 48))

        # Convert to grayscale
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        # Normalize
        img = img.astype(np.float32) / 255.0

        # NCHW: [1, 1, H, W]
        img = img[np.newaxis, np.newaxis, :, :]

        input_name = self.models.emotion_session.get_inputs()[0].name

        outputs = self.models.emotion_session.run(
            None,
            {input_name: img}
        )[0]

        labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

        pred_idx = int(np.argmax(outputs))
        score = float(outputs[0][pred_idx])

        return EmotionResult(
            label=labels[pred_idx],
            score=score
        )


    def _predict_age(self, aligned_face: np.ndarray):
        if self.models.age_model is None:
            return None

        img = cv2.resize(aligned_face, (128, 128))
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(np.transpose(img, (2, 0, 1)))[None].to(self.device)

        age = self.models.age_model(img).cpu().numpy().flatten()[0]
        return float(age)

    # ======================================================
    # Main pipeline
    # ======================================================
    def process_frame(self, frame: np.ndarray):
        """
        Full pipeline:
          detect → align → embed → recognize → optional attributes
        """
        results = []
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        faces = self._detect_faces(frame)

        for face in faces:
            # -------------------------
            # Bounding box + score
            # -------------------------
            x1, y1, x2, y2 = face.bbox.astype(int)
            score = float(getattr(face, "det_score", 1.0))

            # Clip bbox to image bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            face_crop = rgb[y1:y2, x1:x2]

            # -------------------------
            # Alignment
            # -------------------------
            if hasattr(face, "kps") and face.kps is not None:
                aligned = align_face(
                    face_crop,
                    face.kps,
                    self.config.target_size
                )
            else:
                aligned = cv2.resize(
                    face_crop,
                    (self.config.target_size, self.config.target_size)
                )

            # -------------------------
            # Recognition
            # -------------------------
            embedding = self._extract_embedding(aligned)

            identity, similarity = match_face(
                embedding,
                self.known_embeddings,
                self.config.recognition_threshold
            )


            # -------------------------
            # Optional attributes
            # -------------------------
            emotion = self._predict_emotion(aligned)
            age = self._predict_age(aligned)

            results.append(
                FaceResult(
                    bbox=[x1, y1, x2, y2],
                    confidence=score,
                    embedding=embedding.tolist(),
                    identity=identity,
                    similarity=similarity,
                    emotion=emotion,
                    age=age,
                )
            )

        return results
