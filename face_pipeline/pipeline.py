import cv2
import numpy as np
import torch
from typing import Dict
from insightface.app import FaceAnalysis
from PIL import Image

from .face_config import FacePipelineConfig
from .models import FaceModels
from .alignment import align_face
from .types import FaceResult, EmotionResult

from .recognition.database import load_face_database
from .recognition.matcher import match_face


class FacePipeline:
    """
    Face analysis pipeline:
      - Face detection & landmarks: InsightFace Buffalo-S
      - Face alignment: 5-point similarity transform (ArcFace only)
      - Face recognition: ArcFace (ONNX)
      - Emotion recognition: ConvNeXt-V2 (HF, raw face crop)
    """

    def __init__(self, config: FacePipelineConfig):
        self.config = config
        self.device = "cuda" if config.use_cuda and torch.cuda.is_available() else "cpu"

        # Load all models
        self.models = FaceModels(config)

        # In-memory identity database
        self.known_embeddings: Dict[str, np.ndarray] = {}

        # Face detector (detection + landmarks)
        ctx_id = 0 if self.device == "cuda" else -1
        self.detector = FaceAnalysis(name="buffalo_s")
        self.detector.prepare(ctx_id=ctx_id)

        print(f"[INFO] FacePipeline initialized | device={self.device}")

    # ======================================================
    # Identity management
    # ======================================================
    def add_known_face(self, name: str, embedding: np.ndarray):
        self.known_embeddings[name] = embedding

    def load_face_database(self, db_dir: str):
        self.known_embeddings = load_face_database(db_dir)

    # ======================================================
    # Detection
    # ======================================================
    def _detect_faces(self, image: np.ndarray):
        return self.detector.get(image)

    # ======================================================
    # Recognition
    # ======================================================
    def _extract_embedding(self, aligned_face: np.ndarray) -> np.ndarray:
        """
        ArcFace embedding extraction.
        Input: aligned RGB face, 112x112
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

    # ======================================================
    # Emotion
    # ======================================================
    def _predict_emotion(self, face_crop: np.ndarray):
        """
        Predict emotion using ConvNeXt-V2 HF model.

        IMPORTANT:
        - Uses RAW face crop (no ArcFace alignment)
        - ConvNeXt expects natural facial geometry
        """
        if self.models.emotion_model is None:
            return None

        # Ensure RGB PIL image
        image = Image.fromarray(face_crop)

        inputs = self.models.emotion_processor(
            image,
            return_tensors="pt"
        )

        if self.config.emotion_use_cuda and torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.models.emotion_model(**inputs)
            logits = outputs.logits

        probs = torch.softmax(logits, dim=-1)
        pred_idx = probs.argmax(-1).item()

        label = self.models.emotion_model.config.id2label[pred_idx]
        score = probs[0, pred_idx].item()

        return EmotionResult(
            label=label,
            score=float(score)
        )

    # ======================================================
    # Age (optional / placeholder)
    # ======================================================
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
          detect → align → embed → recognize → emotion
        """
        results = []
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = self._detect_faces(frame)

        for face in faces:
            # Bounding box
            x1, y1, x2, y2 = face.bbox.astype(int)
            score = float(getattr(face, "det_score", 1.0))

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            # Raw face crop (for emotion)
            face_crop = rgb[y1:y2, x1:x2]

            # Alignment (for recognition only)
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

            # Recognition
            embedding = self._extract_embedding(aligned)
            identity, similarity = match_face(
                embedding,
                self.known_embeddings,
                self.config.recognition_threshold
            )

            # Emotion (RAW face crop)
            emotion = self._predict_emotion(face_crop)

            results.append(
                FaceResult(
                    bbox=[x1, y1, x2, y2],
                    confidence=score,
                    embedding=embedding.tolist(),
                    identity=identity,
                    similarity=similarity,
                    emotion=emotion,
                    age=None,
                )
            )

        return results
