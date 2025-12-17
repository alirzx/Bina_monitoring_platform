import os
import torch
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoImageProcessor, AutoModelForImageClassification

from .face_config import FacePipelineConfig

# --------------------------------------------------
# Hugging Face info for ONNX-based face models ONLY
# --------------------------------------------------
MODEL_HF_INFO = {
    "arcface": {
        "repo_id": "LPDoctor/insightface",
        "filename": "models/buffalo_l/w600k_r50.onnx"
    },
}

# --------------------------------------------------
# Utility: download ONNX models if missing
# --------------------------------------------------
def download_model_if_missing(name: str, path: str, token: str):
    import shutil

    path = os.path.abspath(path)
    target_dir = os.path.dirname(path)

    if not os.path.exists(target_dir):
        os.makedirs(target_dir, exist_ok=True)
        print(f"[INFO] Created directory: {target_dir}")

    if os.path.exists(path):
        print(f"[INFO] {name} exists at {path}")
        return

    if name not in MODEL_HF_INFO:
        print(f"[WARNING] No HF info for {name}, skipping download")
        return

    info = MODEL_HF_INFO[name]
    print(f"[DOWNLOAD] Fetching {name} from Hugging Face Hub ...")

    local_path = hf_hub_download(
        repo_id=info["repo_id"],
        filename=info["filename"],
        token=token,
        cache_dir="models",
    )

    shutil.copy(local_path, path)
    print(f"[DONE] {name} saved to {path}")


# ==================================================
# FaceModels container
# ==================================================
class FaceModels:
    def __init__(self, config: FacePipelineConfig):
        self.config = config

        # -------------------------
        # Device selection
        # -------------------------
        self.device = (
            "cuda"
            if config.use_cuda and torch.cuda.is_available()
            else "cpu"
        )

        # -------------------------
        # Download + load ONNX models
        # -------------------------
        download_model_if_missing("det", config.det_path, config.hf_token)
        download_model_if_missing("arcface", config.arcface_path, config.hf_token)

        self.det_session = self._load_onnx(config.det_path)
        self.arcface_session = self._load_onnx(config.arcface_path)

        # -------------------------
        # Load Emotion Model (HF)
        # -------------------------
        self.emotion_processor = None
        self.emotion_model = None

        if hasattr(config, "emotion_model_repo"):
            try:
                print(
                    f"[HF] Loading emotion model: {config.emotion_model_repo}"
                )

                self.emotion_processor = AutoImageProcessor.from_pretrained(
                    config.emotion_model_repo,
                    token=config.hf_token
                )

                self.emotion_model = AutoModelForImageClassification.from_pretrained(
                    config.emotion_model_repo,
                    token=config.hf_token
                )

                emotion_device = (
                    "cuda"
                    if config.emotion_use_cuda and torch.cuda.is_available()
                    else "cpu"
                )

                self.emotion_model.to(emotion_device)
                self.emotion_model.eval()

                self.emotion_device = emotion_device

                print(
                    f"[INFO] Emotion model loaded on {emotion_device}"
                )

            except Exception as e:
                print(
                    f"[ERROR] Failed to load emotion model: {e}"
                )
        else:
            print(
                "[INFO] No emotion_model_repo specified, skipping emotion model"
            )

        # -------------------------
        # Age model (not used yet)
        # -------------------------
        self.age_model = None

    # --------------------------------------------------
    # Helpers
    # --------------------------------------------------
    def _load_onnx(self, path: str):
        providers = ["CPUExecutionProvider"]
        print(f"[ONNX] Loading {path}")
        return ort.InferenceSession(path, providers=providers)

    def _load_torch_model(self, path: str):
        if not os.path.exists(path):
            print(f"[WARNING] Torch model not found: {path}")
            return None

        model = torch.load(path, map_location=self.device)
        model.eval()
        model.to(self.device)
        print(f"[TORCH] Loaded {path} on {self.device}")
        return model
