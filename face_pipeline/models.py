import os
import torch
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from .face_config import FacePipelineConfig

# Correct Hugging Face model paths
MODEL_HF_INFO = {
    # "det": {
    #     "repo_id": "LPDoctor/insightface",
    #     "filename": "models/buffalo_l/det_10g.onnx"
    # },
    "arcface": {
        "repo_id": "LPDoctor/insightface",
        "filename": "models/buffalo_l/w600k_r50.onnx"
    },
    # If you ever want age/emotion later:
    # "age": {"repo_id": "...", "filename": "..."},
    # "emotion": {"repo_id": "...", "filename": "..."}
}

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
    print(f"[INFO] Copying model from cache: {local_path}")
    shutil.copy(local_path, path)
    print(f"[DONE] {name} saved to {path}")


class FaceModels:
    def __init__(self, config: FacePipelineConfig):
        self.config = config
        self.device = "cpu"  # CPU only

        # Download missing detection + recognition models
        download_model_if_missing("det", config.det_path, config.hf_token)
        download_model_if_missing("arcface", config.arcface_path, config.hf_token)

        # Load ONNX models
        self.det_session = self._load_onnx(config.det_path)
        self.arcface_session = self._load_onnx(config.arcface_path)

        # ---------------------------
        # Load FER Emotion ONNX model
        # ---------------------------
        self.emotion_session = None
        if hasattr(config, "emotion_path") and os.path.exists(config.emotion_path):
            self.emotion_session = self._load_onnx(config.emotion_path)
            print(f"[INFO] FER emotion model loaded from {config.emotion_path}")
        else:
            print(f"[WARNING] FER emotion model not found at {getattr(config, 'emotion_path', None)}")

        # Age model placeholder
        self.age_model = None

    def _load_onnx(self, path: str):
        providers = ["CPUExecutionProvider"]
        print(f"[ONNX] Loading {path} with providers {providers}")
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
