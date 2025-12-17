import os
from dataclasses import dataclass

@dataclass
class FacePipelineConfig:
    # Model paths
    det_path: str = os.path.join("models", "det_10g.onnx")       # new detection model
    arcface_path: str = os.path.join("models", "w600k_r50.onnx")
    age_path: str = os.path.join("models", "genderage.onnx")
    emotion_model_repo: str = "DrGM/DrGM-ConvNeXt-V2L-Facial-Emotion-Recognition"
    emotion_use_cuda: bool = False
    # emotion_path: str = r"D:\hami_system_sharif\Jail_reporter\models\fer_onnx_model.onnx"



    # Face embedding
    embedding_size: int = 512
    recognition_threshold: float = 0.9

    # Face alignment
    target_size: int = 112

    # Device
    use_cuda: bool = False

    # Hugging Face token
    hf_token: str = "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"
